import os
from typing import List, Tuple, Dict, Optional
import torch

import _1_dataloading.WR603RDataManager as WR603R
import _2_preprocessing.Normalization as N
import _2_preprocessing.MovingWindow as MW
import _2_preprocessing.Difference as D
import _2_preprocessing.GraphUtils as G
import _3_processing.dataset.Dataset1D as Dataset
import _4_model.cil.Common as Common
from _4_model.cil.MoST_CIL import Function, Model

GPU: bool = torch.cuda.is_available()


def stageTrain_MoST_CIL(dataset: Dataset.Dataset1D, replayData: Optional[List[Tuple[torch.Tensor, int]]],
                        model: torch.nn.Module, currentStageLabels, epochs: int = 300, lr: float = 0.001,
                        routeRatio: float = 1.0, conRatio: float = 0.1, printInfo: bool = False):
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

            lossRoute = Function.groupRoutingLoss(aux)

            lossCon = Function.contrastiveLoss(z, label)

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
    loadFromFile: bool = False

    for times in range(10):
        print(times)
        filePath = '../result/model/most-stdgcn-100/{}'.format(times)
        if not os.path.exists(filePath):
            os.makedirs(filePath)

        print("stage1 start")
        stage1model = Model.MoST_CIL(18, 5, 5, G.degreeNorm(WR603R.getAdjMatrix()), initExperts=3)
        if loadFromFile:
            stage1model.load_state_dict(torch.load(os.path.join(filePath, 'stage1.pkl')))
            if GPU:
                stage1model.cuda()
        else:
            stage1model = stageTrain_MoST_CIL(stage1DatasetTrain, None, stage1model, [0, 1, 2, 3, 4], epochs=300)
            stage1replay = Common.selectExemplars(stage1DatasetTrain, stage1model, 100, None)
        print("stage1 end")
        print('stage1 data test correct rate: {:.2f}%'.format(Common.stageTest(stage1DatasetTest, stage1model)))
        if not loadFromFile:
            torch.save(stage1model.state_dict(), os.path.join(filePath, 'stage1.pkl'))

        print("stage2 start")
        stage2model = Common.expandModel(stage1model, 2)
        stage2model.prepareNewStage(2)
        if loadFromFile:
            stage2model.load_state_dict(torch.load(os.path.join(filePath, 'stage2.pkl')))
            if GPU:
                stage2model.cuda()
        else:
            stage2model = stageTrain_MoST_CIL(stage2DatasetTrain, stage1replay, stage2model, [5, 6], epochs=100)
            stage2replay = Common.selectExemplars(stage2DatasetTrain, stage2model, 100, stage1replay)
        print("stage2 end")
        if testPerStage:
            print('stage1 data test correct rate: {:.2f}%'.format(Common.stageTest(stage1DatasetTest, stage2model)))
            print('stage2 data test correct rate: {:.2f}%'.format(Common.stageTest(stage2DatasetTest, stage2model)))
        else:
            print('stage2 data test correct rate: {:.2f}%'.format(Common.stageTest(stage2DatasetTestAll, stage2model)))
        if not loadFromFile:
            torch.save(stage2model.state_dict(), os.path.join(filePath, 'stage2.pkl'))

        print("stage3 start")
        stage3model = Common.expandModel(stage2model, 2)
        stage3model.prepareNewStage(2)
        if loadFromFile:
            stage3model.load_state_dict(torch.load(os.path.join(filePath, 'stage3.pkl')))
            if GPU:
                stage3model.cuda()
        else:
            stage3model = stageTrain_MoST_CIL(stage3DatasetTrain, stage2replay, stage3model, [7, 8], epochs=100)
            stage3replay = Common.selectExemplars(stage3DatasetTrain, stage3model, 100, stage2replay)
        print("stage3 end")
        if testPerStage:
            print('stage1 data test correct rate: {:.2f}%'.format(Common.stageTest(stage1DatasetTest, stage3model)))
            print('stage2 data test correct rate: {:.2f}%'.format(Common.stageTest(stage2DatasetTest, stage3model)))
            print('stage3 data test correct rate: {:.2f}%'.format(Common.stageTest(stage3DatasetTest, stage3model)))
        else:
            print('stage3 data test correct rate: {:.2f}%'.format(Common.stageTest(stage3DatasetTestAll, stage3model)))
        if not loadFromFile:
            torch.save(stage3model.state_dict(), os.path.join(filePath, 'stage3.pkl'))

        print("stage4 start")
        stage4model = Common.expandModel(stage3model, 2)
        stage4model.prepareNewStage(2)
        if loadFromFile:
            stage4model.load_state_dict(torch.load(os.path.join(filePath, 'stage4.pkl')))
            if GPU:
                stage4model.cuda()
        else:
            stage4model = stageTrain_MoST_CIL(stage4DatasetTrain, stage3replay, stage4model, [9, 10], epochs=100)
            # stage4replay = Common.selectExemplars(stage4DatasetTrain, stage4model, 100, stage3replay)
        print("stage4 end")
        if testPerStage:
            print('stage1 data test correct rate: {:.2f}%'.format(Common.stageTest(stage1DatasetTest, stage4model)))
            print('stage2 data test correct rate: {:.2f}%'.format(Common.stageTest(stage2DatasetTest, stage4model)))
            print('stage3 data test correct rate: {:.2f}%'.format(Common.stageTest(stage3DatasetTest, stage4model)))
            print('stage4 data test correct rate: {:.2f}%'.format(Common.stageTest(stage4DatasetTest, stage4model)))
        else:
            print('stage4 data test correct rate: {:.2f}%'.format(Common.stageTest(stage4DatasetTestAll, stage4model)))
        if not loadFromFile:
            torch.save(stage4model.state_dict(), os.path.join(filePath, 'stage4.pkl'))
