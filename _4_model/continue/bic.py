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


class BiasCorrectionLayer(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.alpha = torch.nn.Parameter(torch.ones(1))
        self.beta = torch.nn.Parameter(torch.zeros(1))

    def forward(self, logits, oldClassNum):
        if oldClassNum >= logits.shape[1]:
            return logits

        corrected = logits.clone()
        corrected[:, oldClassNum:] = (
                self.alpha * logits[:, oldClassNum:] + self.beta
        )
        return corrected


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


def stageTrain(dataset: Dataset.Dataset1D, replayData: Optional[List[Tuple[torch.Tensor, int]]], model: torch.nn.Module,
               epochs: int = 300, lr: float = 0.001):
    if replayData is not None:
        replayDataset = Dataset.TensorHandler(replayData, False)
        fullDataset = Dataset.merge(dataset, replayDataset)
    else:
        fullDataset = dataset

    print(fullDataset.count())
    dataloader = fullDataset.getLoader(64)

    model.train()
    ceLoss = torch.nn.CrossEntropyLoss()

    optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=5e-4)
    scheduler = torch.optim.lr_scheduler.MultiStepLR(optimizer, [int(epochs * 0.25), int(epochs * 0.5), int(epochs * 0.75)], gamma=0.5)

    if GPU:
        model.cuda()
        ceLoss.cuda()

    for epoch in range(1, epochs + 1):
        correctCount, lossCount = 0, 0
        for feature, label in dataloader:
            if GPU:
                feature, label = feature.cuda(), label.cuda()
            optimizer.zero_grad()
            predict = model(feature)
            loss = ceLoss(predict, label)
            loss.backward()
            optimizer.step()
            _, outputType = torch.max(predict.data, 1)
            correctCount += torch.eq(outputType, label).sum().item()
            lossCount += loss.item()
        if epoch % 10 == 0:
            print('epoch {} correct rate: {:.2f}%'.format(epoch, 100 * correctCount / len(fullDataset)))
            print('loss: {:.3f}'.format(lossCount))
        scheduler.step()

    return model


def stageBias(exemplars: List[Tuple[torch.Tensor, int]], model: torch.nn.Module, oldClassNum: int,
              epochs: int = 200, lr: float = 0.001):
    dataset = Dataset.TensorHandler(exemplars, False)
    dataloader = dataset.getLoader(64)

    model.eval()
    for p in model.parameters():
        p.requires_grad = False

    bic = BiasCorrectionLayer()
    ceLoss = torch.nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(bic.parameters(), lr=lr)

    if GPU:
        model.cuda()
        bic.cuda()
        ceLoss.cuda()

    for epoch in range(1, epochs + 1):
        lossSum, correct = 0, 0
        for feature, label in dataloader:
            if GPU:
                feature, label = feature.cuda(), label.cuda()

            with torch.no_grad():
                logits = model(feature)

            corrected = bic(logits, oldClassNum)
            loss = ceLoss(corrected, label)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            _, pred = torch.max(corrected.data, 1)
            correct += torch.eq(pred, label).sum().item()
            lossSum += loss.item()

        if epoch % 200 == 0:
            print(
                f'[Stage-B] epoch {epoch} | '
                f'acc: {100 * correct / len(dataset):.2f}% | '
                f'loss: {lossSum:.3f} | '
                f'alpha={bic.alpha.item():.3f}, beta={bic.beta.item():.3f}'
            )
    return bic


def stageTest(dataset: Dataset.Dataset1D, model: torch.nn.Module, bic: Optional[torch.nn.Module] = None, oldClassNum: int = 0):
    dataloader = dataset.getLoader(64)

    model.eval()
    if bic is not None:
        bic.eval()

    if GPU:
        model.cuda()
        if bic is not None:
            bic.cuda()

    correctCount = 0

    for feature, label in dataloader:
        if GPU:
            feature, label = feature.cuda(), label.cuda()
        logits = model(feature)
        if bic is not None:
            logits = bic(logits, oldClassNum)
        _, pred = torch.max(logits, 1)
        correctCount += torch.eq(pred, label).sum().item()

    testAcc = correctCount / len(dataset)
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
        filePath = './result/model/bic-stdgcn/{}'.format(times)
        if not os.path.exists(filePath):
            os.makedirs(filePath)

        print("stage1 start")
        stage1model = STDGCN.STDGCN(18, 5, 5, WR603R.getAdjMatrix())
        # stage1model = stageTrain(stage1DatasetTrain, None, stage1model, epochs=300)
        stage1model.load_state_dict(torch.load(os.path.join(filePath, 'stage1.pkl')))
        stage1replay = selectExemplars(stage1DatasetTrain, 100, None)
        print("stage1 end")
        print('stage1 data test correct rate: {:.2f}%'.format(stageTest(stage1DatasetTest, stage1model, None, 0)))
        # torch.save(stage1model.state_dict(), os.path.join(filePath, 'stage1.pkl'))

        print("stage2 start")
        stage2model = expandModel(stage1model, 2)
        stage2model = stageTrain(stage2DatasetTrain, stage1replay, stage2model, epochs=100)
        stage2replay = selectExemplars(stage2DatasetTrain, 100, stage1replay)
        stage2bic = stageBias(stage2replay, stage2model, 5, epochs=1000)
        print("stage2 end")
        print('stage1 data test correct rate: {:.2f}%'.format(stageTest(stage1DatasetTest, stage2model, stage2bic, 5)))
        print('stage2 data test correct rate: {:.2f}%'.format(stageTest(stage2DatasetTest, stage2model, stage2bic, 5)))
        torch.save(stage2model.state_dict(), os.path.join(filePath, 'stage2.pkl'))

        print("stage3 start")
        stage3model = expandModel(stage2model, 2)
        stage3model = stageTrain(stage3DatasetTrain, stage2replay, stage3model, epochs=100)
        stage3replay = selectExemplars(stage3DatasetTrain, 100, stage2replay)
        stage3bic = stageBias(stage3replay, stage3model, 7, epochs=1000)
        print("stage3 end")
        print('stage1 data test correct rate: {:.2f}%'.format(stageTest(stage1DatasetTest, stage3model, stage3bic, 7)))
        print('stage2 data test correct rate: {:.2f}%'.format(stageTest(stage2DatasetTest, stage3model, stage3bic, 7)))
        print('stage3 data test correct rate: {:.2f}%'.format(stageTest(stage3DatasetTest, stage3model, stage3bic, 7)))
        torch.save(stage3model.state_dict(), os.path.join(filePath, 'stage3.pkl'))

        print("stage4 start")
        stage4model = expandModel(stage3model, 2)
        stage4model = stageTrain(stage4DatasetTrain, stage3replay, stage4model, epochs=100)
        stage4replay = selectExemplars(stage4DatasetTrain, 100, stage3replay)
        stage4bic = stageBias(stage4replay, stage4model, 9, epochs=1000)
        print("stage4 end")
        print('stage1 data test correct rate: {:.2f}%'.format(stageTest(stage1DatasetTest, stage4model, stage4bic, 9)))
        print('stage2 data test correct rate: {:.2f}%'.format(stageTest(stage2DatasetTest, stage4model, stage4bic, 9)))
        print('stage3 data test correct rate: {:.2f}%'.format(stageTest(stage3DatasetTest, stage4model, stage4bic, 9)))
        print('stage4 data test correct rate: {:.2f}%'.format(stageTest(stage4DatasetTest, stage4model, stage4bic, 9)))
        torch.save(stage4model.state_dict(), os.path.join(filePath, 'stage4.pkl'))
