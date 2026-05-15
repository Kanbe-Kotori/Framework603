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
    :param oldModel: must have "output" layer
    :param n: new class num
    :param freezeOld: TODO not tested, maybe bug
    :return: newModel
    """
    newModel = copy.deepcopy(oldModel)

    numClassOld = oldModel.output.out_features
    new_output = torch.nn.Linear(oldModel.output.in_features, numClassOld + n)
    with torch.no_grad():
        new_output.weight[:numClassOld] = oldModel.output.weight
        new_output.bias[:numClassOld] = oldModel.output.bias

    newModel.output = new_output
    if freezeOld:
        newModel.output.weight[:numClassOld].requires_grad = False
        newModel.output.bias[:numClassOld].requires_grad = False
    return newModel


def getGradVector(model: torch.nn.Module) -> torch.Tensor:
    vec = []
    for p in model.parameters():
        if p.grad is not None:
            vec.append(p.grad.view(-1))
        else:
            vec.append(torch.zeros_like(p).view(-1))
    return torch.cat(vec)


def setGradVector(model: torch.nn.Module, grad: torch.Tensor):
    pointer = 0
    for p in model.parameters():
        num_param = p.numel()
        if p.grad is None:
            p.grad = torch.zeros_like(p)
        p.grad.copy_(grad[pointer:pointer + num_param].view_as(p))
        pointer += num_param


def projectGrad(g, g_mem):
    if torch.dot(g, g_mem) >= 0:
        return g

    coef = torch.dot(g, g_mem) / (torch.norm(g_mem) ** 2 + 1e-12)
    g_new = g - coef * g_mem
    return g_new


def stageTrain(dataset: Dataset.Dataset1D, replayData: Optional[List[Tuple[torch.Tensor, int]]],
               model: torch.nn.Module, epochs: int = 300, lr=0.001):
    dataloader = dataset.getLoader(64)
    model.train()

    ceLoss = torch.nn.CrossEntropyLoss()
    # if replayData is None:
    optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=5e-4)
    scheduler = torch.optim.lr_scheduler.MultiStepLR(optimizer, [int(epochs * 0.25), int(epochs * 0.5), int(epochs * 0.75)], gamma=0.5)
    # else:
    #     optimizer = torch.optim.SGD(model.parameters(), lr=lr, weight_decay=5e-4)
    #     scheduler = torch.optim.lr_scheduler.StepLR(optimizer, 10, gamma=0.5)

    if GPU:
        model.cuda()
        ceLoss.cuda()

    if replayData is not None:
        memoryLoader = Dataset.TensorHandler(replayData, False).getLoader(len(replayData))
    else:
        memoryLoader = None

    for epoch in range(1, epochs + 1):
        correctCount, lossCount = 0, 0

        for (feature, label) in dataloader:
            if GPU:
                feature, label = feature.cuda(), label.cuda()

            optimizer.zero_grad()
            predict = model(feature)
            loss = ceLoss(predict, label)
            loss.backward()
            gradCurrent = getGradVector(model)

            if memoryLoader is not None:
                memFeature, memLabel = next(iter(memoryLoader))
                if GPU:
                    memFeature, memLabel = memFeature.cuda(), memLabel.cuda()
                optimizer.zero_grad()
                memPredict = model(memFeature)
                mem_loss = ceLoss(memPredict, memLabel)
                mem_loss.backward()
                memoryGrads = getGradVector(model)
            else:
                memoryGrads = None

            if memoryGrads is not None:
                new_grad = projectGrad(gradCurrent, memoryGrads)
                setGradVector(model, new_grad)

            optimizer.step()
            _, out = torch.max(predict.data, 1)
            correctCount += torch.eq(out, label).sum().item()
            lossCount += loss.item()

        if epoch % 10 == 0:
            print("epoch {} correct rate: {:.2f}%".format(
                epoch, 100 * correctCount / len(dataset)))
            print("loss: {:.3f}".format(lossCount))

        scheduler.step()

    return model


def selectExemplars(dataset: Dataset.Dataset1D, k: int, oldExemplars: Optional[List[Tuple[torch.Tensor, int]]],
                    seed: int = 19260817) -> List[Tuple[torch.Tensor, int]]:
    import random
    random.seed(seed)

    newLabels: List[int] = dataset.getLabels()
    oldLabels = set()
    if oldExemplars is not None:
        for tensor, label in oldExemplars:
            oldLabels.add(label)

    classList = sorted(set(newLabels).union(oldLabels))
    numPerClass = k // len(classList)

    exemplarsByClass: Dict[int, List[torch.Tensor]] = {c: [] for c in classList}

    if oldExemplars is not None:
        for feature, label in oldExemplars:
            exemplarsByClass[label].append(feature)
        for label in oldLabels:
            if len(exemplarsByClass[label]) > numPerClass:
                exemplarsByClass[label] = random.sample(exemplarsByClass[label], numPerClass)

    dataByClass: Dict[int, List[torch.Tensor]] = {c: [] for c in newLabels}
    for feature, label in dataset.listData:
        dataByClass[label].append(feature)

    for label in newLabels:
        current = len(exemplarsByClass[label])
        need = numPerClass - current
        candidates = dataByClass[label]
        if not candidates:
            continue
        chosen = random.sample(candidates, min(need, len(candidates)))
        exemplarsByClass[label].extend(chosen)

    result: List[Tuple[torch.Tensor, int]] = []
    for label in classList:
        for feat in exemplarsByClass[label]:
            result.append((feat, label))

    return result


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
        filePath = './result/model/gem-stdgcn/{}'.format(times)
        if not os.path.exists(filePath):
            os.makedirs(filePath)

        print("stage1 start")
        stage1model = STDGCN.STDGCN(18, 5, 5, WR603R.getAdjMatrix())
        # stage1model = stageTrain(stage1DatasetTrain, None, stage1model, epochs=300)
        stage1model.load_state_dict(torch.load(os.path.join(filePath, 'stage1.pkl')))
        stage1replay = selectExemplars(stage1DatasetTrain, 100, None)
        print("stage1 end")
        print('stage1 data test correct rate: {:.2f}%'.format(stageTest(stage1DatasetTest, stage1model)))
        # torch.save(stage1model.state_dict(), os.path.join(filePath, 'stage1.pkl'))

        print("stage2 start")
        stage2model = expandModel(stage1model, 2)
        stage2model = stageTrain(stage2DatasetTrain, stage1replay, stage2model, epochs=100)
        stage2replay = selectExemplars(stage2DatasetTrain, 100, stage1replay)
        print("stage2 end")
        print('stage1 data test correct rate: {:.2f}%'.format(stageTest(stage1DatasetTest, stage2model)))
        print('stage2 data test correct rate: {:.2f}%'.format(stageTest(stage2DatasetTest, stage2model)))
        torch.save(stage2model.state_dict(), os.path.join(filePath, 'stage2.pkl'))

        print("stage3 start")
        stage3model = expandModel(stage2model, 2)
        stage3model = stageTrain(stage3DatasetTrain, stage2replay, stage3model, epochs=100)
        stage3replay = selectExemplars(stage3DatasetTrain, 100, stage2replay)
        print("stage3 end")
        print('stage1 data test correct rate: {:.2f}%'.format(stageTest(stage1DatasetTest, stage3model)))
        print('stage2 data test correct rate: {:.2f}%'.format(stageTest(stage2DatasetTest, stage3model)))
        print('stage3 data test correct rate: {:.2f}%'.format(stageTest(stage3DatasetTest, stage3model)))
        torch.save(stage3model.state_dict(), os.path.join(filePath, 'stage3.pkl'))

        print("stage4 start")
        stage4model = expandModel(stage3model, 2)
        stage4model = stageTrain(stage4DatasetTrain, stage3replay, stage4model, epochs=100)
        stage4replay = selectExemplars(stage4DatasetTrain, 100, stage3replay)
        print("stage4 end")
        print('stage1 data test correct rate: {:.2f}%'.format(stageTest(stage1DatasetTest, stage4model)))
        print('stage2 data test correct rate: {:.2f}%'.format(stageTest(stage2DatasetTest, stage4model)))
        print('stage3 data test correct rate: {:.2f}%'.format(stageTest(stage3DatasetTest, stage4model)))
        print('stage4 data test correct rate: {:.2f}%'.format(stageTest(stage4DatasetTest, stage4model)))
        torch.save(stage4model.state_dict(), os.path.join(filePath, 'stage4.pkl'))
