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
import _4_model.cil.Common as Common

GPU: bool = torch.cuda.is_available()


def setSeed(seed: int):
    random.seed(seed)
    torch.manual_seed(seed)
    if GPU:
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)


def selectExemplars_DER(
    dataset: Dataset.Dataset1D, model: torch.nn.Module, k: int,
    oldExemplars: Optional[List[Tuple[torch.Tensor, int, torch.Tensor]]]
) -> List[Tuple[torch.Tensor, int, torch.Tensor]]:
    model.eval()
    if GPU:
        model.cuda()

    oldClasses = set()
    if oldExemplars is not None:
        for _, y, _ in oldExemplars:
            oldClasses.add(y)
    newClasses = dataset.getLabels()
    allClasses = sorted(oldClasses | set(newClasses))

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
        if y in newDict:
            newDict[y].append(x)

    for c in newClasses:
        samples = newDict[c]
        random.shuffle(samples)
        samples = samples[:m]

        for x in samples:
            xInput = x.unsqueeze(0)
            if GPU:
                xInput = xInput.cuda()
            with torch.no_grad():
                logits = model(xInput).squeeze(0).detach().cpu()
            newExemplars.append((x.cpu(), c, logits))

    return newExemplars


def stageTrain_DER(dataset: Dataset.Dataset1D, replayData: Optional[List[Tuple[torch.Tensor, int, torch.Tensor]]],
                   model: torch.nn.Module, epochs: int = 300, ratio: float = 0.01,
                   replayRatio: float = 1.0, lr: float = 0.001, printInfo: bool = False) -> torch.nn.Module:
    dataloader = dataset.getLoader(64)
    model.train()
    ceLoss = torch.nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=5e-4)
    # scheduler = torch.optim.lr_scheduler.MultiStepLR(optimizer, [int(epochs * 0.25), int(epochs * 0.5), int(epochs * 0.75)], gamma=0.5)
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
            loss = loss1

            if replayData is not None and len(replayData) > 0:
                random.shuffle(replayData)
                B = min(feature.shape[0], len(replayData))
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

                replayPredict = model(features)
                loss2 = ceLoss(replayPredict, labels)
                diff = (replayPredict[:, :maxC] - softLabel) ** 2
                loss3 = (diff * mask).sum() / mask.sum()
                loss = loss + replayRatio * loss2 + ratio * loss3
            else:
                loss2 = torch.tensor(0.)
                loss3 = torch.tensor(0.)

            loss.backward()
            optimizer.step()

            _, outputType = torch.max(predict.data, 1)
            correctCount += torch.eq(outputType, label).sum().item()
            lossCount1 += loss1.item()
            lossCount2 += loss2.item() * replayRatio
            lossCount3 += loss3.item() * ratio

        if printInfo and epoch % 10 == 0:
            print('epoch {} correct rate: {:.2f}%'.format(epoch, 100 * correctCount / len(dataset)))
            print('loss: {:.3f}, {:.3f}+{:.3f}'.format(lossCount1, lossCount2, lossCount3))
        # scheduler.step()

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

    # stage1Data = [MW.noOverLap(d, 128) for d in stage1Data]
    # stage2Data = [MW.noOverLap(d, 128) for d in stage2Data]
    # stage3Data = [MW.noOverLap(d, 128) for d in stage3Data]
    # stage4Data = [MW.noOverLap(d, 128) for d in stage4Data]

    stage1Dataset = Dataset.SDHandler(stage1Data)
    stage2Dataset = Dataset.SDHandler(stage2Data)
    stage3Dataset = Dataset.SDHandler(stage3Data)
    stage4Dataset = Dataset.SDHandler(stage4Data)

    splitSeed = 19260817

    stage1DatasetTrain, stage1DatasetTest = Dataset.split(stage1Dataset, ratio=0.7, seed=splitSeed)
    stage2DatasetTrain, stage2DatasetTest = Dataset.split(stage2Dataset, ratio=0.7, seed=splitSeed)
    stage3DatasetTrain, stage3DatasetTest = Dataset.split(stage3Dataset, ratio=0.7, seed=splitSeed)
    stage4DatasetTrain, stage4DatasetTest = Dataset.split(stage4Dataset, ratio=0.7, seed=splitSeed)

    stage2DatasetTestAll = Dataset.merge(stage1DatasetTest, stage2DatasetTest)
    stage3DatasetTestAll = Dataset.merge(stage2DatasetTestAll, stage3DatasetTest)
    stage4DatasetTestAll = Dataset.merge(stage3DatasetTestAll, stage4DatasetTest)

    testPerStage: bool = False
    loadFromFile: bool = True
    outputCM: bool = True

    # seeds = [19260817 + i for i in range(10)]
    matrix = torch.zeros([11, 11], dtype=torch.long)
    for times in range(10):
        # setSeed(seeds[times])
        # print('seed: {}'.format(seeds[times]))
        print(times)

        filePath = './result/model/DER++/{}'.format(times)
        if not os.path.exists(filePath):
            os.makedirs(filePath)

        print("stage1 start")
        stage1model = STDGCN.STDGCN(18, 5, 5, G.degreeNorm(WR603R.getAdjMatrix()))
        # stage1model = DBL.CWCNN(outputType=5)
        if loadFromFile:
            stage1model.load_state_dict(torch.load(os.path.join(filePath, 'stage1.pkl')))
            if GPU:
                stage1model.cuda()
        else:
            stage1model = stageTrain_DER(stage1DatasetTrain, None, stage1model, epochs=300, ratio=0.01, replayRatio=1.0, printInfo=True)
            stage1replay = selectExemplars_DER(stage1DatasetTrain, stage1model, 100, None)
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
            stage2model = stageTrain_DER(stage2DatasetTrain, stage1replay, stage2model, epochs=300, ratio=0.01, replayRatio=1.0, printInfo=True)
            stage2replay = selectExemplars_DER(stage2DatasetTrain, stage2model, 100, stage1replay)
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
            stage3model = stageTrain_DER(stage3DatasetTrain, stage2replay, stage3model, epochs=300, ratio=0.01, replayRatio=1.0, printInfo=True)
            stage3replay = selectExemplars_DER(stage3DatasetTrain, stage3model, 100, stage2replay)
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
            stage4model = stageTrain_DER(stage4DatasetTrain, stage3replay, stage4model, epochs=300, ratio=0.01, replayRatio=1.0, printInfo=True)
            stage4replay = selectExemplars_DER(stage4DatasetTrain, stage4model, 100, stage3replay)
        print("stage4 end")
        if testPerStage:
            print('stage1 data test correct rate: {:.2f}%'.format(Common.stageTest(stage1DatasetTest, stage4model)))
            print('stage2 data test correct rate: {:.2f}%'.format(Common.stageTest(stage2DatasetTest, stage4model)))
            print('stage3 data test correct rate: {:.2f}%'.format(Common.stageTest(stage3DatasetTest, stage4model)))
            print('stage4 data test correct rate: {:.2f}%'.format(Common.stageTest(stage4DatasetTest, stage4model)))
        else:
            result = Common.stageTest(stage4DatasetTestAll, stage4model, returnCM=outputCM)
            if outputCM:
                matrix += result[1]
                acc = result[0]
            else:
                acc = result
            print('stage4 data test correct rate: {:.2f}%'.format(acc))
        if not loadFromFile:
            torch.save(stage4model.state_dict(), os.path.join(filePath, 'stage4.pkl'))

    if outputCM:
        print(matrix)
