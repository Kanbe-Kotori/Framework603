import copy
import os
import random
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


def selectExemplars(dataset: Dataset.Dataset1D, model: torch.nn.Module, k: int,
                    oldExemplars: Optional[List[Tuple[torch.Tensor, int, torch.Tensor]]]) -> List[Tuple[torch.Tensor, int, torch.Tensor]]:
    model.eval()
    if GPU:
        model.cuda()

    oldClasses = set()
    if oldExemplars is not None:
        for _, y, _ in oldExemplars:
            oldClasses.add(y)
    newClasses = dataset.getLabels()
    allClasses = sorted(oldClasses | newClasses)

    m = k // len(allClasses)
    newExemplars: List[Tuple[torch.Tensor, int, torch.Tensor]] = []

    if oldExemplars is not None:
        oldDict: Dict[int, List[Tuple[torch.Tensor, int, torch.Tensor]]] = {c: [] for c in oldClasses}
        for item in oldExemplars:
            oldDict[item[1]].append(item)

        for c in oldClasses:
            kept = oldDict[c][:m]
            newExemplars.extend(kept)

    newDict: Dict[int, List[torch.Tensor]] = {c: [] for c in newClasses}
    for x, y in dataset:
        y = int(y)
        if y in newClasses:
            newDict[y].append(x)

    for c in newClasses:
        samples = newDict[c]
        random.shuffle(samples)
        samples = samples[:m]

        for x in samples:
            x = x.unsqueeze(0)
            if GPU:
                x = x.cuda()
            with torch.no_grad():
                logits = model(x).squeeze(0).detach().cpu()
            newExemplars.append((x.cpu().squeeze(0), c, logits))

    return newExemplars


def stageTrain(dataset: Dataset.Dataset1D, replayData: Optional[List[Tuple[torch.Tensor, int, torch.Tensor]]],
               model: torch.nn.Module, epochs: int = 300, ratio: float = 1.0, lr: float = 0.001) -> torch.nn.Module:
    dataloader = dataset.getLoader(64)

    model.train()

    ceLoss = torch.nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=5e-4)
    scheduler = torch.optim.lr_scheduler.MultiStepLR(optimizer,[int(epochs * 0.25), int(epochs * 0.5), int(epochs * 0.75)], gamma=0.5)
    if GPU:
        model.cuda()
        ceLoss.cuda()

    for epoch in range(1, epochs + 1):
        correctCount, lossCount1, lossCount2, lossCount3 = 0, 0, 0, 0
        for (feature, label) in dataloader:
            if GPU:
                feature, label = feature.cuda(), label.cuda()
            optimizer.zero_grad()
            predict = model(feature)

            loss1 = ceLoss(predict, label)
            loss1.backward()
            optimizer.step()

            _, outputType = torch.max(predict.data, 1)
            correctCount += torch.eq(outputType, label).sum().item()
            lossCount1 += loss1.item()

        if replayData is not None:
            random.shuffle(replayData)
            B = 64
            batch = replayData[:B]

            features = torch.stack([x for x, _, _ in batch])
            labels = torch.tensor([y for _, y, _ in batch], dtype=torch.long)
            maxC = max(z.shape[0] for _, _, z in batch)
            softLabel = torch.zeros(B, maxC)
            mask = torch.zeros(B, maxC)

            for i, (_, _, z) in enumerate(batch):
                c = z.shape[0]
                softLabel[i, :c] = z
                mask[i, :c] = 1.0

            if GPU:
                features = features.cuda()
                labels = labels.cuda()
                softLabel = softLabel.cuda()
                mask = mask.cuda()

            optimizer.zero_grad()
            predict = model(features)
            loss2 = ceLoss(predict, labels)
            diff = (predict[:, :maxC] - softLabel) ** 2
            loss3 = (diff * mask).sum() / mask.sum()

            (loss2 + ratio * loss3).backward()
            optimizer.step()
            lossCount2 += loss2.item()
            lossCount3 += loss3.item() * ratio

        if epoch % 10 == 0:
            print('epoch {} correct rate: {:.2f}%'.format(epoch, 100 * correctCount / len(dataset)))
            print('loss: {:.3f}, {:.3f}+{:.3f}'.format(lossCount1, lossCount2, lossCount3))
        scheduler.step()

    return model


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
        filePath = './result/model/der-stdgcn/{}'.format(times)
        if not os.path.exists(filePath):
            os.makedirs(filePath)

        print("stage1 start")
        stage1model = STDGCN.STDGCN(18, 5, 5, WR603R.getAdjMatrix())
        # stage1model = stageTrain(stage1DatasetTrain, None, stage1model, epochs=300)
        stage1model.load_state_dict(torch.load(os.path.join(filePath, 'stage1.pkl')))
        stage1replay = selectExemplars(stage1DatasetTrain, stage1model, 100, None)
        print("stage1 end")
        print('stage1 data test correct rate: {:.2f}%'.format(stageTest(stage1DatasetTest, stage1model)))
        # torch.save(stage1model.state_dict(), os.path.join(filePath, 'stage1.pkl'))

        print("stage2 start")
        stage2model = expandModel(stage1model, 2)
        stage2model = stageTrain(stage2DatasetTrain, stage1replay, stage2model, epochs=100)
        stage2replay = selectExemplars(stage2DatasetTrain, stage2model, 100, stage1replay)
        print("stage2 end")
        print('stage1 data test correct rate: {:.2f}%'.format(stageTest(stage1DatasetTest, stage2model)))
        print('stage2 data test correct rate: {:.2f}%'.format(stageTest(stage2DatasetTest, stage2model)))
        torch.save(stage2model.state_dict(), os.path.join(filePath, 'stage2.pkl'))

        print("stage3 start")
        stage3model = expandModel(stage2model, 2)
        stage3model = stageTrain(stage3DatasetTrain, stage2replay, stage3model, epochs=100)
        stage3replay = selectExemplars(stage3DatasetTrain, stage3model, 100, stage2replay)
        print("stage3 end")
        print('stage1 data test correct rate: {:.2f}%'.format(stageTest(stage1DatasetTest, stage3model)))
        print('stage2 data test correct rate: {:.2f}%'.format(stageTest(stage2DatasetTest, stage3model)))
        print('stage3 data test correct rate: {:.2f}%'.format(stageTest(stage3DatasetTest, stage3model)))
        torch.save(stage3model.state_dict(), os.path.join(filePath, 'stage3.pkl'))

        print("stage4 start")
        stage4model = expandModel(stage3model, 2)
        stage4model = stageTrain(stage4DatasetTrain, stage3replay, stage4model, epochs=100)
        stage4replay = selectExemplars(stage4DatasetTrain, stage4model, 100, stage3replay)
        print("stage4 end")
        print('stage1 data test correct rate: {:.2f}%'.format(stageTest(stage1DatasetTest, stage4model)))
        print('stage2 data test correct rate: {:.2f}%'.format(stageTest(stage2DatasetTest, stage4model)))
        print('stage3 data test correct rate: {:.2f}%'.format(stageTest(stage3DatasetTest, stage4model)))
        print('stage4 data test correct rate: {:.2f}%'.format(stageTest(stage4DatasetTest, stage4model)))
        torch.save(stage4model.state_dict(), os.path.join(filePath, 'stage4.pkl'))
