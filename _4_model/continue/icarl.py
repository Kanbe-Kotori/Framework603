import copy
import os
from typing import List, Tuple, Dict, Optional
import torch

import _1_dataloading.WR603RDataManager as WR603R
import _2_preprocessing.Normalization as N
import _2_preprocessing.MovingWindow as MW
import _2_preprocessing.Difference as D
import _2_preprocessing.GraphUtils as G
import _3_processing.dataset.Dataset1D as Dataset
import _4_model.classifier.multichannel.STDGCN as STDGCN

GPU: bool = torch.cuda.is_available()


def expandModel(oldModel, n: int, freezeOld=False):
    """
    Clone and expand oldModel
    :param oldModel: must have "output" layer (nn.Linear)
    :param n: number of new classes
    :param freezeOld: whether to freeze old class weights in output layer
    :return: newModel
    """
    newModel = copy.deepcopy(oldModel)

    numClassOld = oldModel.output.out_features
    in_features = oldModel.output.in_features

    new_output = torch.nn.Linear(in_features, numClassOld + n)

    with torch.no_grad():
        new_output.weight[:numClassOld].copy_(oldModel.output.weight)
        new_output.bias[:numClassOld].copy_(oldModel.output.bias)

    if freezeOld:
        weight_mask = torch.ones_like(new_output.weight).cuda()
        bias_mask = torch.ones_like(new_output.bias).cuda()

        weight_mask[:numClassOld] = 0.0
        bias_mask[:numClassOld] = 0.0

        new_output.weight.register_hook(lambda grad: grad * weight_mask)
        new_output.bias.register_hook(lambda grad: grad * bias_mask)

    newModel.output = new_output
    return newModel


def stageTrain(dataset: Dataset.Dataset1D, replayData: Optional[List[Tuple[torch.Tensor, int]]],
               oldModel: Optional[torch.nn.Module], newModel: torch.nn.Module, epochs: int = 300,
               T=2, ratio=5, lr=0.001):
    if replayData is not None:
        replayDataset = Dataset.TensorHandler(replayData)
        fullDataset = Dataset.merge(dataset, replayDataset)
    else:
        fullDataset = dataset
    print(fullDataset.count())
    dataloader = fullDataset.getLoader(64)

    if oldModel is not None:
        oldModel.eval()
    newModel.train()

    ceLoss = torch.nn.CrossEntropyLoss()
    kdLoss = torch.nn.KLDivLoss(reduction="batchmean")
    optimizer = torch.optim.Adam(newModel.parameters(), lr=lr, weight_decay=5e-4)
    scheduler = torch.optim.lr_scheduler.MultiStepLR(optimizer, [int(epochs*0.25), int(epochs*0.5), int(epochs*0.75)], gamma=0.5)

    if GPU:
        if oldModel is not None:
            oldModel.cuda()
        newModel.cuda()
        ceLoss.cuda()
        kdLoss.cuda()

    for epoch in range(1, epochs+1):
        correctCount, lossCount1, lossCount2 = 0, 0, 0
        for (feature, label) in dataloader:
            if GPU:
                (feature, label) = (feature.cuda(), label.cuda())
            optimizer.zero_grad()
            predict = newModel(feature)
            loss1 = ceLoss(predict, label)
            if oldModel is not None:
                with torch.no_grad():
                    score = oldModel(feature).detach()
                loss2 = kdLoss(
                    torch.log_softmax(predict[:, :score.shape[1]] / T, dim=1),
                    torch.softmax(score / T, dim=1)
                ) * (T * T)
            else:
                loss2 = torch.tensor(0.).cuda() if GPU else torch.tensor(0.)
            loss = loss1 + ratio * loss2
            loss.backward()
            optimizer.step()
            (_, outputType) = torch.max(predict.data, 1)
            correctCount += torch.eq(outputType, label).sum().item()
            lossCount1 += loss1.item()
            lossCount2 += loss2.item()
        if epoch % 10 == 0:
            print('epoch {} correct rate: {:.2f}%'.format(epoch, 100 * correctCount / len(fullDataset)))
            print('loss: {:.3f}+{:.3f}'.format(lossCount1, lossCount2 * ratio))
        scheduler.step()

    return newModel


def selectExemplars(dataset: Dataset.Dataset1D, model: torch.nn.Module, k: int,
                    oldExemplars: Optional[List[Tuple[torch.Tensor, int]]]) -> List[Tuple[torch.Tensor, int]]:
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
            exemplarDict[label].append(tensor[:numPerClass])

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
        latentCenter = latentCenter / latentCenter.norm()

        running_sum = torch.zeros_like(latentCenter)

        chosen = []
        for k_i in range(numPerClass):
            remain_idx = list(set(range(classData.shape[0])) - set(chosen))
            scores = []

            for idx in remain_idx:
                candidate = (running_sum + latent[idx]) / (len(chosen) + 1)
                candidate = candidate / candidate.norm()
                scores.append((candidate @ latentCenter).item())

            best_idx = remain_idx[int(torch.tensor(scores).argmax())]
            chosen.append(best_idx)
            running_sum += latent[best_idx]

        for idx in chosen:
            exemplarDict[label].append(classData[idx].cpu())

    result: List[Tuple[torch.Tensor, int]] = []
    for label in classList:
        if len(exemplarDict[label]) > 0:
            tensor = torch.stack(exemplarDict[label], dim=0)
            if tensor.ndim == 5:
                tensor = tensor.reshape([-1, tensor.shape[2], tensor.shape[3], tensor.shape[4]])
            result.append((tensor, label))

    return result


def stageTest(dataset: Dataset.Dataset1D, model: torch.nn.Module, exemplars: List[Tuple[torch.Tensor, int]]):
    dataloader = dataset.getLoader(64)

    model.eval()
    if GPU:
        model.cuda()

    class_means = {}
    for tensor, label in exemplars:
        if GPU:
            tensor = tensor.cuda()

        with torch.no_grad():
            latent = model.latent(tensor)
            latent = latent / (latent.norm(dim=1, keepdim=True) + 1e-8)

        class_means[label] = latent.mean(dim=0)
        class_means[label] = class_means[label] / class_means[label].norm()

    class_list = sorted(class_means.keys())
    proto_matrix = torch.stack([class_means[c] for c in class_list], dim=0)

    correctCount = 0
    for feature, label in dataloader:
        if GPU:
            feature = feature.cuda()

        with torch.no_grad():
            latent = model.latent(feature)
            latent = latent / (latent.norm(dim=1, keepdim=True) + 1e-8)
            sim = latent @ proto_matrix.T
            pred_idx = sim.argmax(dim=1)
            pred_labels = torch.tensor([class_list[i] for i in pred_idx])

        correctCount += (pred_labels == label).sum().item()

    return 100 * correctCount / len(dataset)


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

    # stage2DatasetTest = Dataset.merge(stage1DatasetTest, stage2DatasetTest)
    # stage3DatasetTest = Dataset.merge(stage2DatasetTest, stage3DatasetTest)
    # stage4DatasetTest = Dataset.merge(stage3DatasetTest, stage4DatasetTest)

    for times in range(1):
        filePath = './result/model/icarl-stdgcn/{}'.format(times)
        if not os.path.exists(filePath):
            os.makedirs(filePath)

        print("stage1 start")
        stage1model = STDGCN.STDGCN(18, 5, 5, WR603R.getAdjMatrix())
        stage1model = stageTrain(stage1DatasetTrain, None, None, stage1model, epochs=300)
        stage1replay = selectExemplars(stage1DatasetTrain, stage1model, 100, None)
        # stage1model.load_state_dict(torch.load(os.path.join(filePath, 'stage1.pkl')))
        print("stage1 end")
        print('stage1 data test correct rate: {:.2f}%'.format(stageTest(stage1DatasetTest, stage1model, stage1replay)))
        torch.save(stage1model.state_dict(), os.path.join(filePath, 'stage1.pkl'))

        print("stage2 start")
        stage2model = expandModel(stage1model, 2)
        stage2model = stageTrain(stage2DatasetTrain, stage1replay, stage1model, stage2model, epochs=100)
        stage2replay = selectExemplars(stage2DatasetTrain, stage2model, 100, stage1replay)
        print("stage2 end")
        print('stage1 data test correct rate: {:.2f}%'.format(stageTest(stage1DatasetTest, stage2model, stage2replay)))
        print('stage2 data test correct rate: {:.2f}%'.format(stageTest(stage2DatasetTest, stage2model, stage2replay)))
        torch.save(stage2model.state_dict(), os.path.join(filePath, 'stage2.pkl'))

        print("stage3 start")
        stage3model = expandModel(stage2model, 2)
        stage3model = stageTrain(stage3DatasetTrain, stage2replay, stage2model, stage3model, epochs=100)
        stage3replay = selectExemplars(stage3DatasetTrain, stage3model, 100, stage2replay)
        print("stage3 end")
        print('stage1 data test correct rate: {:.2f}%'.format(stageTest(stage1DatasetTest, stage3model, stage3replay)))
        print('stage2 data test correct rate: {:.2f}%'.format(stageTest(stage2DatasetTest, stage3model, stage3replay)))
        print('stage3 data test correct rate: {:.2f}%'.format(stageTest(stage3DatasetTest, stage3model, stage3replay)))
        torch.save(stage3model.state_dict(), os.path.join(filePath, 'stage3.pkl'))

        print("stage4 start")
        stage4model = expandModel(stage3model, 2)
        stage4model = stageTrain(stage4DatasetTrain, stage3replay, stage3model, stage4model, epochs=100)
        stage4replay = selectExemplars(stage4DatasetTrain, stage4model, 100, stage3replay)
        print("stage4 end")
        print('stage1 data test correct rate: {:.2f}%'.format(stageTest(stage1DatasetTest, stage4model, stage4replay)))
        print('stage2 data test correct rate: {:.2f}%'.format(stageTest(stage2DatasetTest, stage4model, stage4replay)))
        print('stage3 data test correct rate: {:.2f}%'.format(stageTest(stage3DatasetTest, stage4model, stage4replay)))
        print('stage4 data test correct rate: {:.2f}%'.format(stageTest(stage4DatasetTest, stage4model, stage4replay)))
        torch.save(stage4model.state_dict(), os.path.join(filePath, 'stage4.pkl'))
