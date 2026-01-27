import copy
import os
from typing import Optional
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


def stageTrain(dataset: Dataset.Dataset1D, oldModel: Optional[torch.nn.Module], newModel: torch.nn.Module,
               epochs: int = 300, T=5, ratio=20, lr=0.001):
    print(dataset.count())
    dataloader = dataset.getLoader(64)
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
            print('epoch {} correct rate: {:.2f}%'.format(epoch, 100 * correctCount / len(dataset)))
            print('loss: {:.3f}+{:.3f}'.format(lossCount1, lossCount2 * ratio))
        scheduler.step()

    return newModel


def stageTest(dataset: Dataset.Dataset1D, model: torch.nn.Module):
    dataloader = dataset.getLoader(64)

    model.eval()
    if GPU:
        model.cuda()

    correctCount = 0
    for (feature, label) in dataloader:
        if GPU:
            (feature, label) = (feature.cuda(), label.cuda())
        modelOutputs = model(feature)
        (_, outputType) = torch.max(modelOutputs, 1)
        correctCount += torch.eq(outputType, label).sum().item()
    testAcc = correctCount / len(dataset)
    # print('test correct rate: {:.2f}%'.format(100 * testAcc))
    return 100 * testAcc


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
        filePath = './result/model/lwf-stdgcn/{}'.format(times)
        if not os.path.exists(filePath):
            os.makedirs(filePath)

        print("stage1 start")
        stage1model = STDGCN.STDGCN(18, 5, 5, WR603R.getAdjMatrix())
        stage1model = stageTrain(stage1DatasetTrain, None, stage1model)
        # stage1model.load_state_dict(torch.load(os.path.join(filePath, 'stage1.pkl')))
        print("stage1 end")
        print('stage1 data test correct rate: {:.2f}%'.format(stageTest(stage1DatasetTest, stage1model)))
        torch.save(stage1model.state_dict(), os.path.join(filePath, 'stage1.pkl'))

        print("stage2 start")
        stage2model = expandModel(stage1model, 2)
        stage2model = stageTrain(stage2DatasetTrain, stage1model, stage2model, epochs=100, ratio=2)
        print("stage2 end")
        print('stage1 data test correct rate: {:.2f}%'.format(stageTest(stage1DatasetTest, stage2model)))
        print('stage2 data test correct rate: {:.2f}%'.format(stageTest(stage2DatasetTest, stage2model)))
        torch.save(stage2model.state_dict(), os.path.join(filePath, 'stage2.pkl'))

        print("stage3 start")
        stage3model = expandModel(stage2model, 2)
        stage3model = stageTrain(stage3DatasetTrain, stage2model, stage3model, epochs=100, ratio=2)
        print("stage3 end")
        print('stage1 data test correct rate: {:.2f}%'.format(stageTest(stage1DatasetTest, stage3model)))
        print('stage2 data test correct rate: {:.2f}%'.format(stageTest(stage2DatasetTest, stage3model)))
        print('stage3 data test correct rate: {:.2f}%'.format(stageTest(stage3DatasetTest, stage3model)))
        torch.save(stage3model.state_dict(), os.path.join(filePath, 'stage3.pkl'))

        print("stage4 start")
        stage4model = expandModel(stage3model, 2)
        stage4model = stageTrain(stage4DatasetTrain, stage3model, stage4model, epochs=100, ratio=2)
        print("stage4 end")
        print('stage1 data test correct rate: {:.2f}%'.format(stageTest(stage1DatasetTest, stage4model)))
        print('stage2 data test correct rate: {:.2f}%'.format(stageTest(stage2DatasetTest, stage4model)))
        print('stage3 data test correct rate: {:.2f}%'.format(stageTest(stage3DatasetTest, stage4model)))
        print('stage4 data test correct rate: {:.2f}%'.format(stageTest(stage4DatasetTest, stage4model)))
        torch.save(stage4model.state_dict(), os.path.join(filePath, 'stage4.pkl'))
