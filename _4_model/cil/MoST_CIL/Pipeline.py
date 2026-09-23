import os
from typing import List, Tuple, Dict, Optional

import numpy
import torch

import _1_dataloading.WR603RDataManager as WR603R
import _2_preprocessing.Normalization as N
import _2_preprocessing.MovingWindow as MW
import _2_preprocessing.Difference as D
import _2_preprocessing.GraphUtils as G
import _3_processing.dataset.Dataset1D as Dataset
import _4_model.cil.Common as Common
from _4_model.cil.MoST_CIL import Function, Model
import _7_visualization.ConfusionMatrix as CM

GPU: bool = torch.cuda.is_available()


def stageTrain_MoST_CIL(dataset: Dataset.Dataset1D, replayData: Optional[List[Tuple[torch.Tensor, int]]],
                        model: torch.nn.Module, currentStageLabels, epochs: int = 300, lr: float = 0.001,
                        routeRatio: float = 1.0, conRatio: float = 0.1, printInfo: bool = True):
    if replayData is not None:
        replayDataset = Dataset.TensorHandler(replayData)
        fullDataset = Dataset.merge(dataset, replayDataset)
    else:
        fullDataset = dataset

    if printInfo:
        print(fullDataset.count())

    dataloader = fullDataset.getLoader(64)

    model.train()

    ceLoss = torch.nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(filter(lambda p: p.requires_grad, model.parameters()), lr=lr, weight_decay=5e-4)
    scheduler = torch.optim.lr_scheduler.MultiStepLR(optimizer, [int(epochs * 0.25), int(epochs * 0.5), int(epochs * 0.75)], gamma=0.5)

    if GPU:
        model.cuda()
        ceLoss.cuda()

    for epoch in range(1, epochs + 1):
        correctCount = 0
        lossCountCE = 0.0
        lossCountRoute = 0.0
        lossCountCon = 0.0

        for feature, label in dataloader:
            if GPU:
                feature = feature.cuda()
                label = label.cuda()

            optimizer.zero_grad()
            predict, z, aux = model(feature, y=label, currentStageLabels=currentStageLabels, return_feature=True, return_aux=True)
            lossCE = ceLoss(predict, label)
            lossRoute = Function.groupRoutingLossV2(aux, new_margin=0.5, old_margin=1)
            lossCon = Function.contrastiveLoss(z, label, temperature=.001)
            loss = (
                lossCE
                + routeRatio * lossRoute
                + conRatio * lossCon
            )

            loss.backward()
            optimizer.step()

            _, outputType = torch.max(predict.data, 1)
            correctCount += torch.eq(outputType, label).sum().item()

            lossCountCE += lossCE.item()
            lossCountRoute += lossRoute.item()
            lossCountCon += lossCon.item()

        if printInfo and epoch % 10 == 0:
            print("epoch {} correct rate: {:.2f}%".format(epoch, 100 * correctCount / len(fullDataset)))
            print("loss: CE {:.3f} + Route {:.3f} + Con {:.3f}".format(lossCountCE, lossCountRoute * routeRatio, lossCountCon * conRatio))

        scheduler.step()

    return model


def stageTest_VCNMC(dataset: Dataset.Dataset1D, model: torch.nn.Module, exemplars: List[Tuple[torch.Tensor, int]], shrink: float = 1e-3, returnCM=False):
    dataloader = dataset.getLoader(64)

    model.eval()
    if GPU:
        model.cuda()

    all_feats = []
    all_labels = []

    for tensor, label in exemplars:
        if GPU:
            tensor = tensor.cuda()

        with torch.no_grad():
            latent = model.latent(tensor)

        all_feats.append(latent)
        all_labels.extend([label] * latent.size(0))

    all_feats = torch.cat(all_feats, dim=0)
    all_labels = torch.tensor(all_labels, device=all_feats.device)

    var = all_feats.var(dim=0, unbiased=False)
    var = var + shrink

    all_feats = all_feats / torch.sqrt(var + 1e-8)
    all_feats = all_feats / (all_feats.norm(dim=1, keepdim=True) + 1e-8)

    class_means = {}
    for c in sorted(set(all_labels.detach().cpu().tolist())):
        mask = all_labels == c
        proto = all_feats[mask].mean(dim=0)
        proto = proto / (proto.norm() + 1e-8)
        class_means[c] = proto

    class_list = sorted(class_means.keys())
    proto_matrix = torch.stack([class_means[c] for c in class_list], dim=0)

    correctCount = 0

    if returnCM:
        num_classes = len(class_list)
        matrix = torch.zeros(num_classes, num_classes, dtype=torch.long)
        label_to_idx = {c: i for i, c in enumerate(class_list)}

    for feature, label in dataloader:
        if GPU:
            feature = feature.cuda()
            label = label.cuda()

        with torch.no_grad():
            latent = model.latent(feature)

            latent = latent / torch.sqrt(var + 1e-8)
            latent = latent / (latent.norm(dim=1, keepdim=True) + 1e-8)

            sim = latent @ proto_matrix.T
            pred_idx = sim.argmax(dim=1)

            pred_labels = torch.tensor(
                [class_list[i.item()] for i in pred_idx],
                device=label.device
            )

        correctCount += (pred_labels == label).sum().item()

        if returnCM:
            pred_for_cm = torch.tensor(
                [label_to_idx[int(p.item())] for p in pred_labels],
                dtype=torch.long
            )
            label_for_cm = torch.tensor(
                [label_to_idx[int(t.item())] for t in label.detach().cpu()],
                dtype=torch.long
            )
            matrix = CM.updateMatrix(pred_for_cm, label_for_cm, matrix)

    if returnCM:
        return 100 * correctCount / len(dataset), matrix
    else:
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

    stage1Data = [D.nOrderDiff(MW.noOverLap(d, 128), 0) for d in stage1Data]
    stage2Data = [D.nOrderDiff(MW.noOverLap(d, 128), 0) for d in stage2Data]
    stage3Data = [D.nOrderDiff(MW.noOverLap(d, 128), 0) for d in stage3Data]
    stage4Data = [D.nOrderDiff(MW.noOverLap(d, 128), 0) for d in stage4Data]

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
    outputCM: bool = True

    CM = numpy.zeros(11, 11)
    for times in range(10):  # range(10):
        print(times)
        filePath = '../result/model/MoST-CIL/{}'.format(times)
        if not os.path.exists(filePath):
            os.makedirs(filePath)

        print("stage1 start")
        stage1model = Model.MoST_CIL(18, 1, 5, G.degreeNorm(WR603R.getAdjMatrix()), initExperts=3)
        # stage1model = ModelV2.MoST_CIL(18, 1, 5, initExperts=3)
        if loadFromFile:
            stage1model.load_state_dict(torch.load(os.path.join(filePath, 'stage1.pkl')))
            if GPU:
                stage1model.cuda()
        else:
            stage1model = stageTrain_MoST_CIL(stage1DatasetTrain, None, stage1model, [0, 1, 2, 3, 4], epochs=300, conRatio=0.1)
        stage1replay = Common.selectExemplars(stage1DatasetTrain, stage1model, 100, None)
        print("stage1 end")
        print('stage1 data test correct rate: {:.2f}%'.format(Common.stageTest(stage1DatasetTest, stage1model)))
        if not loadFromFile:
            torch.save(stage1model.state_dict(), os.path.join(filePath, 'stage1.pkl'))
        torch.cuda.empty_cache()

        print("stage2 start")
        stage2model = Common.expandModel(stage1model, 2, False)
        stage2model.prepareNewStage(2)
        if loadFromFile:
            stage2model.load_state_dict(torch.load(os.path.join(filePath, 'stage2.pkl')))
            if GPU:
                stage2model.cuda()
        else:
            stage2model = stageTrain_MoST_CIL(stage2DatasetTrain, stage1replay, stage2model, [5, 6], epochs=300, routeRatio=0.2, conRatio=0.1)
        stage2replay = Common.selectExemplars(stage2DatasetTrain, stage2model, 100, stage1replay)
        print("stage2 end")
        if testPerStage:
            print('stage1 data test correct rate: {:.2f}%'.format(stageTest_VCNMC(stage1DatasetTest, stage2model, stage2replay)))
            print('stage2 data test correct rate: {:.2f}%'.format(stageTest_VCNMC(stage2DatasetTest, stage2model, stage2replay)))
        else:
            print('stage2 data test correct rate: {:.2f}%'.format(stageTest_VCNMC(stage2DatasetTestAll, stage2model, stage2replay)))
        if not loadFromFile:
            torch.save(stage2model.state_dict(), os.path.join(filePath, 'stage2.pkl'))
        torch.cuda.empty_cache()

        print("stage3 start")
        stage3model = Common.expandModel(stage2model, 2, False)
        stage3model.prepareNewStage(2)
        if loadFromFile:
            stage3model.load_state_dict(torch.load(os.path.join(filePath, 'stage3.pkl')))
            if GPU:
                stage3model.cuda()
        else:
            stage3model = stageTrain_MoST_CIL(stage3DatasetTrain, stage2replay, stage3model, [7, 8], epochs=300, routeRatio=0.2, conRatio=0.01)
        stage3replay = Common.selectExemplars(stage3DatasetTrain, stage3model, 100, stage2replay)
        print("stage3 end")
        if testPerStage:
            print('stage1 data test correct rate: {:.2f}%'.format(stageTest_VCNMC(stage1DatasetTest, stage3model, stage3replay)))
            print('stage2 data test correct rate: {:.2f}%'.format(stageTest_VCNMC(stage2DatasetTest, stage3model, stage3replay)))
            print('stage3 data test correct rate: {:.2f}%'.format(stageTest_VCNMC(stage3DatasetTest, stage3model, stage3replay)))
        else:
            print('stage3 data test correct rate: {:.2f}%'.format(stageTest_VCNMC(stage3DatasetTestAll, stage3model, stage3replay)))
        if not loadFromFile:
            torch.save(stage3model.state_dict(), os.path.join(filePath, 'stage3-4.pkl'))
        torch.cuda.empty_cache()

        print("stage4 start")
        stage4model = Common.expandModel(stage3model, 2, False)
        stage4model.prepareNewStage(2)
        if loadFromFile:
            stage4model.load_state_dict(torch.load(os.path.join(filePath, 'stage4.pkl')))
            if GPU:
                stage4model.cuda()
        else:
            stage4model = stageTrain_MoST_CIL(stage4DatasetTrain, stage3replay, stage4model, [9, 10], epochs=300, routeRatio=0.2, conRatio=0.1)
        stage4replay = Common.selectExemplars(stage4DatasetTrain, stage4model, 100, stage3replay)
        print("stage4 end")
        if testPerStage:
            print('stage1 data test correct rate: {:.2f}%'.format(stageTest_VCNMC(stage1DatasetTest, stage4model, stage4replay)))
            print('stage2 data test correct rate: {:.2f}%'.format(stageTest_VCNMC(stage2DatasetTest, stage4model, stage4replay)))
            print('stage3 data test correct rate: {:.2f}%'.format(stageTest_VCNMC(stage3DatasetTest, stage4model, stage4replay)))
            print('stage4 data test correct rate: {:.2f}%'.format(stageTest_VCNMC(stage4DatasetTest, stage4model, stage4replay)))
        else:
            result = stageTest_VCNMC(stage4DatasetTestAll, stage4model, stage4replay, returnCM=outputCM)
            if outputCM:
                CM += result[1]
                acc = result[0]
            else:
                acc = result
            print('stage4 data test correct rate: {:.2f}%'.format(acc))
        if not loadFromFile:
            torch.save(stage4model.state_dict(), os.path.join(filePath, 'stage4.pkl'))
        torch.cuda.empty_cache()

    if outputCM:
        print(CM)
