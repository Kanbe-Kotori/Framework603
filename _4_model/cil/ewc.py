import copy
import os
from typing import Optional, List, Dict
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


def computeFisher(model, dataset, samples=None) -> Dict:
    assert len(dataset) >= 1

    model.eval()
    dataloader = dataset.getLoader(1)

    fisher = {name: torch.zeros_like(p) for name, p in model.named_parameters()}

    count = 0
    for feature, label in dataloader:
        if samples is not None and count >= samples:
            break

        count += 1

        if GPU:
            feature, label = feature.cuda(), label.cuda()

        model.zero_grad()

        output = model(feature)
        loss = torch.nn.functional.cross_entropy(output, label)
        loss.backward()

        for name, param in model.named_parameters():
            if param.grad is not None:
                fisher[name] += param.grad.data.pow(2)

    for name in fisher:
        fisher[name] /= count

    return fisher


def mergeFisher(listFisher: List[Dict]):
    merged = {}

    for name in listFisher[0]:
        merged[name] = torch.zeros_like(listFisher[0][name])

    for f in listFisher:
        for name in f:
            if f[name].shape == merged[name].shape:
                merged[name] += f[name]
            else:
                min_shape0 = min(f[name].shape[0], merged[name].shape[0])

                if f[name].dim() == 1:
                    merged[name][:min_shape0] += f[name][:min_shape0]
                elif f[name].dim() == 2:
                    merged[name][:min_shape0] += f[name][:min_shape0]
                else:
                    raise ValueError(f"Unexpected tensor shape: {f[name].shape}")

    for name in merged:
        merged[name] /= len(listFisher)

    return merged


def stageTrain_EWC(dataset: Dataset.Dataset1D, oldModel: Optional[torch.nn.Module], newModel: torch.nn.Module,
               fisher: Optional[Dict] = None, epochs: int = 300, ratio=2000, lr=0.001):
    print(dataset.count())
    dataloader = dataset.getLoader(64)
    if oldModel is not None and fisher is not None:
        oldModel.eval()
        oldModelParams = {name: p.detach().clone() for name, p in oldModel.named_parameters()}
    else:
        oldModelParams = None
    newModel.train()

    ceLoss = torch.nn.CrossEntropyLoss()
    # if oldModel is None:
    optimizer = torch.optim.Adam(newModel.parameters(), lr=lr, weight_decay=5e-4)
    scheduler = torch.optim.lr_scheduler.MultiStepLR(optimizer, [int(epochs * 0.25), int(epochs * 0.5), int(epochs * 0.75)], gamma=0.5)
    # else:
    #     optimizer = torch.optim.SGD(newModel.parameters(), lr=lr, weight_decay=5e-4)
    #     scheduler = torch.optim.lr_scheduler.StepLR(optimizer, 10, gamma=0.5)

    if GPU:
        if oldModel is not None:
            oldModel.cuda()
        newModel.cuda()
        ceLoss.cuda()

    for epoch in range(1, epochs + 1):
        correctCount, lossCount1, lossCount2 = 0, 0, 0
        for (feature, label) in dataloader:
            if GPU:
                (feature, label) = (feature.cuda(), label.cuda())
            optimizer.zero_grad()
            predict = newModel(feature)
            loss1 = ceLoss(predict, label)
            if oldModel is not None and fisher is not None:
                loss2 = 0
                for name, param in newModel.named_parameters():
                    if "output" in name:
                        old_param = oldModelParams[name]
                        old_size = old_param.shape[0]
                        fish_size = fisher[name].shape[0]
                        valid = min(old_size, fish_size)

                        loss2 += (fisher[name][:valid] *
                                  (param[:valid] - old_param[:valid]).pow(2)).sum()
                    else:
                        loss2 += (fisher[name] * (param - oldModelParams[name]).pow(2)).sum()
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
            print('epoch {} correct rate: {:.2f}%'.format(epoch, 100 * correctCount / len(dataset)))
            print('loss: {:.3f}+{:.3f}'.format(lossCount1, lossCount2 * ratio))
        scheduler.step()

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
    loadFromFile: bool = False

    for times in range(10):
        print(times)
        filePath = './result/model/ewc-stdgcn/{}'.format(times)
        if not os.path.exists(filePath):
            os.makedirs(filePath)

        print("stage1 start")
        stage1model = STDGCN.STDGCN(18, 5, 5, G.degreeNorm(WR603R.getAdjMatrix()))
        if loadFromFile:
            stage1model.load_state_dict(torch.load(os.path.join(filePath, 'stage1.pkl')))
            if GPU:
                stage1model.cuda()
        else:
            stage1model = stageTrain_EWC(stage1DatasetTrain, None, stage1model)
        print("stage1 end")
        print('stage1 data test correct rate: {:.2f}%'.format(Common.stageTest(stage1DatasetTest, stage1model)))
        if not loadFromFile:
            torch.save(stage1model.state_dict(), os.path.join(filePath, 'stage1.pkl'))

        print("stage2 start")
        stage2model = Common.expandModel(stage1model, 2)
        if loadFromFile:
            stage2model.load_state_dict(torch.load(os.path.join(filePath, 'stage2.pkl')))
            if GPU:
                stage2model.cuda()
        else:
            stage2model = stageTrain_EWC(stage2DatasetTrain, stage1model, stage2model, epochs=100, ratio=2)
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
        if loadFromFile:
            stage3model.load_state_dict(torch.load(os.path.join(filePath, 'stage3.pkl')))
            if GPU:
                stage3model.cuda()
        else:
            stage3model = stageTrain_EWC(stage3DatasetTrain, stage2model, stage3model, epochs=100, ratio=2)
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
        if loadFromFile:
            stage4model.load_state_dict(torch.load(os.path.join(filePath, 'stage4.pkl')))
            if GPU:
                stage4model.cuda()
        else:
            stage4model = stageTrain_EWC(stage4DatasetTrain, stage3model, stage4model, epochs=100, ratio=2)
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