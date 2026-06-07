import os
from typing import List, Tuple, Dict, Optional
import torch
import torch.nn as nn

from imblearn.ensemble import BalancedRandomForestClassifier

import _1_dataloading.WR603RDataManager as WR603R
import _2_preprocessing.Normalization as N
import _2_preprocessing.MovingWindow as MW
import _2_preprocessing.Difference as D
import _2_preprocessing.GraphUtils as G
import _3_processing.dataset.Dataset1D as Dataset
import _4_model.classifier.multichannel.STDGCN as STDGCN
import _4_model.cil.Common as Common
import warnings
warnings.filterwarnings("ignore")

GPU: bool = torch.cuda.is_available()


def forwardWithFeature(model: torch.nn.Module, feature: torch.Tensor):
    z = model.latent(feature)
    predict = model.output(z)
    return predict, z


def supervisedContrastiveLoss(features: torch.Tensor, labels: torch.Tensor, temperature: float = 0.07, eps: float = 1e-8):
    """
    features: [B, D]
    labels: [B]
    """
    device = features.device
    labels = labels.view(-1, 1)

    features = nn.functional.normalize(features, dim=1)

    similarity = torch.matmul(features, features.T) / temperature

    logits_mask = torch.ones_like(similarity, device=device)
    logits_mask.fill_diagonal_(0)

    positive_mask = torch.eq(labels, labels.T).float().to(device)
    positive_mask = positive_mask * logits_mask

    similarity = similarity - similarity.max(dim=1, keepdim=True)[0].detach()

    exp_logits = torch.exp(similarity) * logits_mask
    log_prob = similarity - torch.log(exp_logits.sum(dim=1, keepdim=True).clamp_min(eps))

    positive_count = positive_mask.sum(dim=1)
    valid = positive_count > 0

    if valid.sum() == 0:
        return features.sum() * 0.0

    mean_log_prob_pos = (positive_mask * log_prob).sum(dim=1) / positive_count.clamp_min(1.0)

    loss = -mean_log_prob_pos[valid].mean()
    return loss


def featureDistillationLoss(
    teacherFeature: torch.Tensor, studentFeature: torch.Tensor,
    temperature: float = 0.07, eps: float = 1e-8
):
    """
    SCKD-style feature-space distillation.

    teacherFeature: [B, D]
    studentFeature: [B, D]
    """
    if teacherFeature.shape[0] <= 1:
        return studentFeature.sum() * 0.0

    teacherFeature = nn.functional.normalize(teacherFeature, dim=1)
    studentFeature = nn.functional.normalize(studentFeature, dim=1)

    teacherSimilarity = torch.matmul(teacherFeature, teacherFeature.T) / temperature
    studentSimilarity = torch.matmul(studentFeature, studentFeature.T) / temperature

    logits_mask = torch.ones_like(teacherSimilarity)
    logits_mask.fill_diagonal_(0)

    teacherSimilarity = teacherSimilarity.masked_fill(logits_mask == 0, -1e9)
    studentSimilarity = studentSimilarity.masked_fill(logits_mask == 0, -1e9)

    teacherProb = torch.softmax(teacherSimilarity, dim=1).detach()
    studentLogProb = torch.log_softmax(studentSimilarity, dim=1)

    loss = -(teacherProb * studentLogProb).sum(dim=1).mean()
    return loss


def selectExemplars_MES(
    dataset: Dataset.Dataset1D, model: torch.nn.Module, k: int,
    oldExemplars: Optional[List[Tuple[torch.Tensor, int]]]
) -> List[Tuple[torch.Tensor, int]]:
    model.eval()

    newLabels: List[int] = dataset.getLabels()
    oldLabels = set()
    if oldExemplars is not None:
        for tensor, label in oldExemplars:
            oldLabels.add(label)

    classList = sorted(set(newLabels).union(oldLabels))
    numPerClass = k // len(classList)

    exemplarDict: Dict[int, List[torch.Tensor]] = {c: [] for c in classList}

    if oldExemplars is not None:
        for tensor, label in oldExemplars:
            for sample in tensor[:numPerClass]:
                exemplarDict[label].append(sample.cpu())

    dataByClass: Dict[int, torch.Tensor] = dataset.getDataByClass()

    for label in newLabels:
        if len(exemplarDict[label]) >= numPerClass:
            continue

        classData = dataByClass[label]
        if GPU:
            classData = classData.cuda()

        with torch.no_grad():
            latent = model.latent(classData)
            latent = latent / (latent.norm(dim=1, keepdim=True) + 1e-8)

        latentCenter = latent.mean(dim=0)
        latentCenter = latentCenter / (latentCenter.norm() + 1e-8)

        running_sum = torch.zeros_like(latentCenter)

        chosen = []
        selectNum = min(numPerClass - len(exemplarDict[label]), classData.shape[0])

        for k_i in range(1, selectNum + 1):
            remain_idx = list(set(range(classData.shape[0])) - set(chosen))
            scores = []

            for idx in remain_idx:
                candidate = (running_sum + latent[idx]) / k_i
                score = torch.norm(latentCenter - candidate, p=2).item()
                scores.append(score)

            best_idx = remain_idx[int(torch.tensor(scores).argmax())]
            chosen.append(best_idx)
            running_sum += latent[best_idx]

        for idx in chosen:
            exemplarDict[label].append(classData[idx].detach().cpu())

    result: List[Tuple[torch.Tensor, int]] = []
    for label in classList:
        if len(exemplarDict[label]) > 0:
            tensor = torch.stack(exemplarDict[label], dim=0)
            if tensor.ndim == 5:
                tensor = tensor.reshape([-1, tensor.shape[2], tensor.shape[3], tensor.shape[4]])
            result.append((tensor, label))

    return result


def stageTest_BRF(
    dataset: Dataset.Dataset1D, model: torch.nn.Module,
    exemplars: List[Tuple[torch.Tensor, int]]
):
    dataloader = dataset.getLoader(64)

    model.eval()
    if GPU:
        model.cuda()

    trainFeatureList = []
    trainLabelList = []

    for tensor, label in exemplars:
        if GPU:
            tensor = tensor.cuda()

        with torch.no_grad():
            latent = model.latent(tensor)
            latent = latent / (latent.norm(dim=1, keepdim=True) + 1e-8)

        trainFeatureList.append(latent.detach().cpu())
        trainLabelList.extend([label] * latent.shape[0])

    trainFeature = torch.cat(trainFeatureList, dim=0).numpy()

    classifier = BalancedRandomForestClassifier(
        n_estimators=100,
        random_state=19260817,
        replacement=True,
        sampling_strategy="all"
    )
    classifier.fit(trainFeature, trainLabelList)

    correctCount = 0

    for feature, label in dataloader:
        if GPU:
            feature = feature.cuda()

        with torch.no_grad():
            latent = model.latent(feature)
            latent = latent / (latent.norm(dim=1, keepdim=True) + 1e-8)

        pred = classifier.predict(latent.detach().cpu().numpy())
        pred = torch.tensor(pred, dtype=label.dtype)

        correctCount += torch.eq(pred, label).sum().item()

    return 100 * correctCount / len(dataset)


def stageTrain_SCLIFD(
    dataset: Dataset.Dataset1D, replayData: Optional[List[Tuple[torch.Tensor, int]]],
    oldModel: Optional[torch.nn.Module], newModel: torch.nn.Module, epochs: int = 300,
    T=0.07, sclRatio=1.0, disRatio=1.0, ceRatio=1.0, lr=0.001, printInfo=False
):
    if replayData is not None:
        replayDataset = Dataset.TensorHandler(replayData)
        fullDataset = Dataset.merge(dataset, replayDataset)
    else:
        fullDataset = dataset
    if printInfo:
        print(fullDataset.count())
    dataloader = fullDataset.getLoader(64)

    if oldModel is not None:
        oldModel.eval()
    newModel.train()

    ceLoss = torch.nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(newModel.parameters(), lr=lr, weight_decay=5e-4)
    if GPU:
        if oldModel is not None:
            oldModel.cuda()
        newModel.cuda()
        ceLoss.cuda()

    for epoch in range(1, epochs + 1):
        correctCount, lossCountCE, lossCountSCL, lossCountDIS = 0, 0, 0, 0
        for (feature, label) in dataloader:
            if GPU:
                (feature, label) = (feature.cuda(), label.cuda())

            optimizer.zero_grad()

            predict, newFeature = forwardWithFeature(newModel, feature)

            lossCE = ceLoss(predict, label)
            lossSCL = supervisedContrastiveLoss(newFeature, label, temperature=T)

            if oldModel is not None:
                with torch.no_grad():
                    _, oldFeature = forwardWithFeature(oldModel, feature)
                lossDIS = featureDistillationLoss(oldFeature, newFeature, temperature=T)
            else:
                lossDIS = torch.tensor(0.).cuda() if GPU else torch.tensor(0.)

            loss = ceRatio * lossCE + sclRatio * lossSCL + disRatio * lossDIS

            loss.backward()
            optimizer.step()

            (_, outputType) = torch.max(predict.data, 1)
            correctCount += torch.eq(outputType, label).sum().item()

            lossCountCE += lossCE.item()
            lossCountSCL += lossSCL.item()
            lossCountDIS += lossDIS.item()

        if printInfo and epoch % 10 == 0:
            print('epoch {} correct rate: {:.2f}%'.format(epoch, 100 * correctCount / len(fullDataset)))
            print('loss: CE {:.3f} + SCL {:.3f} + DIS {:.3f}'.format(
                lossCountCE * ceRatio,
                lossCountSCL * sclRatio,
                lossCountDIS * disRatio
            ))

    return newModel


if __name__ == '__main__':
    stage1Data = WR603R.labeledFault(["normal", "falan", "gunziguding", "gunzimosun", "gunziqueshi"], 0)
    stage2Data = WR603R.labeledFault(["tanhuang2", "xuangua"], 0)
    stage3Data = WR603R.labeledFault(["gunzikasi_rightback", "gunziqueshi_rightback"], 0)
    stage4Data = WR603R.labeledFault(["falan_2mm", "tanhuang"], 0)

    stage1Data = [WR603R.serialize(d) for d in stage1Data]
    stage2Data = [WR603R.serialize(d) for d in stage2Data]
    stage3Data = [WR603R.serialize(d) for d in stage3Data]
    stage4Data = [WR603R.serialize(d) for d in stage4Data]

    stage1Data, rangeMin, rangeMax = N.rangeNormAll(stage1Data, -1, 1)
    stage2Data = [N.rangeNorm(d, rangeMin, rangeMax, -1, 1) for d in stage2Data]
    stage3Data = [N.rangeNorm(d, rangeMin, rangeMax, -1, 1) for d in stage3Data]
    stage4Data = [N.rangeNorm(d, rangeMin, rangeMax, -1, 1) for d in stage4Data]

    stage1Data = [D.nOrderDiff(MW.noOverLap(d, 128), 4) for d in stage1Data]
    stage2Data = [D.nOrderDiff(MW.noOverLap(d, 128), 4) for d in stage2Data]
    stage3Data = [D.nOrderDiff(MW.noOverLap(d, 128), 4) for d in stage3Data]
    stage4Data = [D.nOrderDiff(MW.noOverLap(d, 128), 4) for d in stage4Data]

    stage1Dataset = Dataset.SDHandler(stage1Data)
    stage2Dataset = Dataset.SDHandler(stage2Data)
    stage3Dataset = Dataset.SDHandler(stage3Data)
    stage4Dataset = Dataset.SDHandler(stage4Data)

    stage1DatasetTrain, stage1DatasetTest = Dataset.split(stage1Dataset, ratio=0.7, seed=19260817)
    stage2DatasetTrain, stage2DatasetTest = Dataset.split(stage2Dataset, ratio=0.7, seed=19260817)
    stage3DatasetTrain, stage3DatasetTest = Dataset.split(stage3Dataset, ratio=0.7, seed=19260817)
    stage4DatasetTrain, stage4DatasetTest = Dataset.split(stage4Dataset, ratio=0.7, seed=19260817)

    stage2DatasetTestAll = Dataset.merge(stage1DatasetTest, stage2DatasetTest)
    stage3DatasetTestAll = Dataset.merge(stage2DatasetTestAll, stage3DatasetTest)
    stage4DatasetTestAll = Dataset.merge(stage3DatasetTestAll, stage4DatasetTest)

    testPerStage: bool = False
    loadFromFile: bool = True
    exemplarSize = [100]

    for size in exemplarSize:
        for times in range(10):
            print(times)
            filePath = './result/model/sclifd-stdgcn-{}/{}'.format(size, times)
            if not os.path.exists(filePath):
                os.makedirs(filePath)

            print("stage1 start")
            stage1model = STDGCN.STDGCN(18, 5, 5, G.degreeNorm(WR603R.getAdjMatrix()))
            if loadFromFile:
                stage1model.load_state_dict(torch.load(os.path.join(filePath, 'stage1.pkl')))
                if GPU:
                    stage1model.cuda()
            else:
                stage1model = stageTrain_SCLIFD(stage1DatasetTrain, None, None, stage1model, epochs=300)
            stage1replay = selectExemplars_MES(stage1DatasetTrain, stage1model, size, None)
            print("stage1 end")
            print('stage1 data test correct rate: {:.2f}%'.format(stageTest_BRF(stage1DatasetTest, stage1model, stage1replay)))
            if not loadFromFile:
                torch.save(stage1model.state_dict(), os.path.join(filePath, 'stage1.pkl'))
            torch.cuda.empty_cache()

            print("stage2 start")
            stage2model = Common.expandModel(stage1model, 2)
            if loadFromFile:
                stage2model.load_state_dict(torch.load(os.path.join(filePath, 'stage2.pkl')))
                if GPU:
                    stage2model.cuda()
            else:
                stage2model = stageTrain_SCLIFD(stage2DatasetTrain, stage1replay, stage1model, stage2model, epochs=300)
            stage2replay = selectExemplars_MES(stage2DatasetTrain, stage2model, size, stage1replay)
            print("stage2 end")
            if testPerStage:
                print('stage1 data test correct rate: {:.2f}%'.format(stageTest_BRF(stage1DatasetTest, stage2model, stage2replay)))
                print('stage2 data test correct rate: {:.2f}%'.format(stageTest_BRF(stage2DatasetTest, stage2model, stage2replay)))
            else:
                print('stage2 data test correct rate: {:.2f}%'.format(stageTest_BRF(stage2DatasetTestAll, stage2model, stage2replay)))
            if not loadFromFile:
                torch.save(stage2model.state_dict(), os.path.join(filePath, 'stage2.pkl'))
            torch.cuda.empty_cache()

            print("stage3 start")
            stage3model = Common.expandModel(stage2model, 2)
            if loadFromFile:
                stage3model.load_state_dict(torch.load(os.path.join(filePath, 'stage3.pkl')))
                if GPU:
                    stage3model.cuda()
            else:
                stage3model = stageTrain_SCLIFD(stage3DatasetTrain, stage2replay, stage2model, stage3model, epochs=300)
            stage3replay = selectExemplars_MES(stage3DatasetTrain, stage3model, size, stage2replay)
            print("stage3 end")
            if testPerStage:
                print('stage1 data test correct rate: {:.2f}%'.format(stageTest_BRF(stage1DatasetTest, stage3model, stage3replay)))
                print('stage2 data test correct rate: {:.2f}%'.format(stageTest_BRF(stage2DatasetTest, stage3model, stage3replay)))
                print('stage3 data test correct rate: {:.2f}%'.format(stageTest_BRF(stage3DatasetTest, stage3model, stage3replay)))
            else:
                print('stage3 data test correct rate: {:.2f}%'.format(stageTest_BRF(stage3DatasetTestAll, stage3model, stage3replay)))
            if not loadFromFile:
                torch.save(stage3model.state_dict(), os.path.join(filePath, 'stage3.pkl'))
            torch.cuda.empty_cache()

            print("stage4 start")
            stage4model = Common.expandModel(stage3model, 2)
            if loadFromFile:
                stage4model.load_state_dict(torch.load(os.path.join(filePath, 'stage4.pkl')))
                if GPU:
                    stage4model.cuda()
            else:
                stage4model = stageTrain_SCLIFD(stage4DatasetTrain, stage3replay, stage3model, stage4model, epochs=300)
            stage4replay = selectExemplars_MES(stage4DatasetTrain, stage4model, size, stage3replay)
            print("stage4 end")
            if testPerStage:
                print('stage1 data test correct rate: {:.2f}%'.format(stageTest_BRF(stage1DatasetTest, stage4model, stage4replay)))
                print('stage2 data test correct rate: {:.2f}%'.format(stageTest_BRF(stage2DatasetTest, stage4model, stage4replay)))
                print('stage3 data test correct rate: {:.2f}%'.format(stageTest_BRF(stage3DatasetTest, stage4model, stage4replay)))
                print('stage4 data test correct rate: {:.2f}%'.format(stageTest_BRF(stage4DatasetTest, stage4model, stage4replay)))
            else:
                print('stage4 data test correct rate: {:.2f}%'.format(stageTest_BRF(stage4DatasetTestAll, stage4model, stage4replay)))
            if not loadFromFile:
                torch.save(stage4model.state_dict(), os.path.join(filePath, 'stage4.pkl'))
            torch.cuda.empty_cache()
