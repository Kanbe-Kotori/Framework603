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
import _4_model.cil.Common as Common

GPU: bool = torch.cuda.is_available()


def stageTrain_iCaRL(
    dataset: Dataset.Dataset1D, replayData: Optional[List[Tuple[torch.Tensor, int]]],
    oldModel: Optional[torch.nn.Module], newModel: torch.nn.Module, epochs: int = 300,
    T=2, ratio=5, lr=0.001, printInfo=False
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
    kdLoss = torch.nn.KLDivLoss(reduction="batchmean")
    optimizer = torch.optim.Adam(newModel.parameters(), lr=lr, weight_decay=5e-4)
    scheduler = torch.optim.lr_scheduler.MultiStepLR(optimizer, [int(epochs * 0.25), int(epochs * 0.5), int(epochs * 0.75)], gamma=0.5)

    if GPU:
        if oldModel is not None:
            oldModel.cuda()
        newModel.cuda()
        ceLoss.cuda()
        kdLoss.cuda()

    for epoch in range(1, epochs + 1):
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
        if printInfo and epoch % 10 == 0:
            print('epoch {} correct rate: {:.2f}%'.format(epoch, 100 * correctCount / len(fullDataset)))
            print('loss: {:.3f}+{:.3f}'.format(lossCount1, lossCount2 * ratio))
        scheduler.step()

    return newModel


def stageTest_iCaRL(dataset: Dataset.Dataset1D, model: torch.nn.Module, exemplars: List[Tuple[torch.Tensor, int]]):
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

    stage2DatasetTestAll = Dataset.merge(stage1DatasetTest, stage2DatasetTest)
    stage3DatasetTestAll = Dataset.merge(stage2DatasetTestAll, stage3DatasetTest)
    stage4DatasetTestAll = Dataset.merge(stage3DatasetTestAll, stage4DatasetTest)

    testPerStage: bool = False
    loadFromFile: bool = True
    exemplarSize = [20]  # [100, 80, 60, 40, 20]

    for size in exemplarSize:
        # print(size)
        for times in range(10):
            print(times)
            filePath = './result/model/icarl-stdgcn-{}/{}'.format(size, times)
            if not os.path.exists(filePath):
                os.makedirs(filePath)

            print("stage1 start")
            stage1model = STDGCN.STDGCN(18, 5, 5, G.degreeNorm(WR603R.getAdjMatrix()))
            if loadFromFile:
                stage1model.load_state_dict(torch.load(os.path.join(filePath, 'stage1.pkl')))
                if GPU:
                    stage1model.cuda()
            else:
                stage1model = stageTrain_iCaRL(stage1DatasetTrain, None, None, stage1model, epochs=300)
            stage1replay = Common.selectExemplars(stage1DatasetTrain, stage1model, size, None)
            print("stage1 end")
            print('stage1 data test correct rate: {:.2f}%'.format(stageTest_iCaRL(stage1DatasetTest, stage1model, stage1replay)))
            if not loadFromFile:
                torch.save(stage1model.state_dict(), os.path.join(filePath, 'stage1.pkl'))

            print("stage2 start")
            stage2model = Common.expandModel(stage1model, 2)
            if loadFromFile:
                stage2model.load_state_dict(torch.load(os.path.join(filePath, 'stage2.pkl')))
                if GPU:
                    stage2model.cuda()
            else:
                stage2model = stageTrain_iCaRL(stage2DatasetTrain, stage1replay, stage1model, stage2model, epochs=100)
            stage2replay = Common.selectExemplars(stage2DatasetTrain, stage2model, size, stage1replay)
            print("stage2 end")
            if testPerStage:
                print('stage1 data test correct rate: {:.2f}%'.format(stageTest_iCaRL(stage1DatasetTest, stage2model, stage2replay)))
                print('stage2 data test correct rate: {:.2f}%'.format(stageTest_iCaRL(stage2DatasetTest, stage2model, stage2replay)))
            else:
                print('stage2 data test correct rate: {:.2f}%'.format(stageTest_iCaRL(stage2DatasetTestAll, stage2model, stage2replay)))
            if not loadFromFile:
                torch.save(stage2model.state_dict(), os.path.join(filePath, 'stage2.pkl'))

            print("stage3 start")
            stage3model = Common.expandModel(stage2model, 2)
            if loadFromFile:
                stage3model.load_state_dict(torch.load(os.path.join(filePath, 'stage3.pkl')))
                if GPU:
                    stage3model.cuda()
            else:
                stage3model = stageTrain_iCaRL(stage3DatasetTrain, stage2replay, stage2model, stage3model, epochs=100)
            stage3replay = Common.selectExemplars(stage3DatasetTrain, stage3model, size, stage2replay)
            print("stage3 end")
            if testPerStage:
                print('stage1 data test correct rate: {:.2f}%'.format(stageTest_iCaRL(stage1DatasetTest, stage3model, stage3replay)))
                print('stage2 data test correct rate: {:.2f}%'.format(stageTest_iCaRL(stage2DatasetTest, stage3model, stage3replay)))
                print('stage3 data test correct rate: {:.2f}%'.format(stageTest_iCaRL(stage3DatasetTest, stage3model, stage3replay)))
            else:
                print('stage3 data test correct rate: {:.2f}%'.format(stageTest_iCaRL(stage3DatasetTestAll, stage3model, stage3replay)))
            if not loadFromFile:
                torch.save(stage3model.state_dict(), os.path.join(filePath, 'stage3.pkl'))

            print("stage4 start")
            stage4model = Common.expandModel(stage3model, 2)
            if loadFromFile:
                stage4model.load_state_dict(torch.load(os.path.join(filePath, 'stage4.pkl')))
                if GPU:
                    stage4model.cuda()
            else:
                stage4model = stageTrain_iCaRL(stage4DatasetTrain, stage3replay, stage3model, stage4model, epochs=100)
            stage4replay = Common.selectExemplars(stage4DatasetTrain, stage4model, size, stage3replay)
            print("stage4 end")
            if testPerStage:
                print('stage1 data test correct rate: {:.2f}%'.format(stageTest_iCaRL(stage1DatasetTest, stage4model, stage4replay)))
                print('stage2 data test correct rate: {:.2f}%'.format(stageTest_iCaRL(stage2DatasetTest, stage4model, stage4replay)))
                print('stage3 data test correct rate: {:.2f}%'.format(stageTest_iCaRL(stage3DatasetTest, stage4model, stage4replay)))
                print('stage4 data test correct rate: {:.2f}%'.format(stageTest_iCaRL(stage4DatasetTest, stage4model, stage4replay)))
            else:
                print('stage4 data test correct rate: {:.2f}%'.format(stageTest_iCaRL(stage4DatasetTestAll, stage4model, stage4replay)))
            if not loadFromFile:
                torch.save(stage4model.state_dict(), os.path.join(filePath, 'stage4.pkl'))
