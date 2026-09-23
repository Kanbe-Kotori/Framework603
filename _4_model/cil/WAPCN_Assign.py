import os
import itertools
from typing import List, Tuple, Dict, Optional
import torch
import torch.nn.functional as F

import _1_dataloading.WR603RDataManager as WR603R
import _2_preprocessing.Normalization as N
import _2_preprocessing.MovingWindow as MW
import _2_preprocessing.Difference as D
import _2_preprocessing.GraphUtils as G
import _3_processing.dataset.Dataset1D as Dataset
import _4_model.classifier.multichannel.STDGCN as STDGCN
import _4_model.cil.Common as Common

GPU: bool = torch.cuda.is_available()


def initPrototypes(numClass: int, featureDim: int, seed: int = 19260817):
    generator = torch.Generator()
    generator.manual_seed(seed)

    prototypes = []
    for _ in range(numClass):
        for _ in range(100):
            v = torch.randn(featureDim, generator=generator)
            for p in prototypes:
                v = v - torch.dot(v, p) / torch.dot(p, p).clamp_min(1e-8) * p
            norm = v.norm()
            if norm > 1e-6:
                prototypes.append(v / norm)
                break

    return torch.stack(prototypes, dim=0)


def expandPrototypes(oldPrototypes: torch.Tensor, n: int, seed: int = 19260817):
    featureDim = oldPrototypes.shape[1]
    generator = torch.Generator()
    generator.manual_seed(seed + oldPrototypes.shape[0])

    prototypes = [p.detach().cpu().clone() for p in oldPrototypes]
    for _ in range(n):
        for _ in range(100):
            v = torch.randn(featureDim, generator=generator)
            for p in prototypes:
                v = v - torch.dot(v, p) / torch.dot(p, p).clamp_min(1e-8) * p
            norm = v.norm()
            if norm > 1e-6:
                prototypes.append(v / norm)
                break

    return torch.stack(prototypes, dim=0)


def linearSumAssignment(cost: torch.Tensor):
    costCpu = cost.detach().cpu()

    try:
        from scipy.optimize import linear_sum_assignment
        rowInd, colInd = linear_sum_assignment(costCpu.numpy())
        return list(rowInd), list(colInd)
    except Exception:
        nRow, nCol = costCpu.shape
        assert nRow <= nCol

        bestCost = None
        bestCols = None

        for cols in itertools.permutations(range(nCol), nRow):
            total = 0.0
            for i, j in enumerate(cols):
                total += costCpu[i, j].item()

            if bestCost is None or total < bestCost:
                bestCost = total
                bestCols = cols

        return list(range(nRow)), list(bestCols)


def assignPrototypes(dataset: Dataset.Dataset1D, model: torch.nn.Module, prototypes: torch.Tensor,
                     currentStageLabels: List[int], printInfo: bool = False):
    model.eval()

    currentStageLabels = sorted(currentStageLabels)
    dataByClass = dataset.getDataByClass()

    centers = []
    for label in currentStageLabels:
        classData = dataByClass[label]
        if GPU:
            classData = classData.cuda()
            model.cuda()

        with torch.no_grad():
            latent = model.latent(classData)
            latent = F.normalize(latent, dim=1)

        center = latent.mean(dim=0)
        center = F.normalize(center, dim=0)
        centers.append(center.detach().cpu())

    centers = torch.stack(centers, dim=0)

    candidatePrototypeIndices = currentStageLabels
    candidatePrototypes = prototypes[candidatePrototypeIndices].detach().cpu()
    candidatePrototypes = F.normalize(candidatePrototypes, dim=1)

    cost = torch.cdist(centers, candidatePrototypes, p=2)
    rowInd, colInd = linearSumAssignment(cost)

    assignedPrototypes = prototypes.detach().cpu().clone()

    for r, c in zip(rowInd, colInd):
        label = currentStageLabels[r]
        protoIndex = candidatePrototypeIndices[c]
        assignedPrototypes[label] = prototypes[protoIndex].detach().cpu()

    if printInfo:
        print("prototype assignment:")
        for r, c in zip(rowInd, colInd):
            label = currentStageLabels[r]
            protoIndex = candidatePrototypeIndices[c]
            print("class {} -> prototype {}".format(label, protoIndex))

    return assignedPrototypes


def getClassPrior(dataset: Dataset.Dataset1D, numClass: int):
    dataloader = dataset.getLoader(256)
    count = torch.zeros(numClass)

    for _, label in dataloader:
        for y in label:
            count[y.item()] += 1

    count = count.clamp_min(1.0)
    prior = count / count.sum()
    return prior


def prototypeLoss(features: torch.Tensor, labels: torch.Tensor, prototypes: torch.Tensor, classPrior: torch.Tensor, tau: float = 0.07):
    features = F.normalize(features, dim=1)
    prototypes = F.normalize(prototypes.to(features.device), dim=1)

    logits = torch.matmul(features, prototypes.T)
    logPrior = torch.log(classPrior.to(features.device).clamp_min(1e-8))
    logits = logits + logPrior.unsqueeze(0)

    return F.cross_entropy(logits / tau, labels)


def supervisedContrastiveLoss(features: torch.Tensor, labels: torch.Tensor, temperature: float = 0.07, eps: float = 1e-8):
    device = features.device
    labels = labels.view(-1, 1)

    features = F.normalize(features, dim=1)
    similarity = torch.matmul(features, features.T) / temperature

    logitsMask = torch.ones_like(similarity, device=device)
    logitsMask.fill_diagonal_(0)

    positiveMask = torch.eq(labels, labels.T).float().to(device)
    positiveMask = positiveMask * logitsMask

    similarity = similarity - similarity.max(dim=1, keepdim=True)[0].detach()

    expLogits = torch.exp(similarity) * logitsMask
    logProb = similarity - torch.log(expLogits.sum(dim=1, keepdim=True).clamp_min(eps))

    positiveCount = positiveMask.sum(dim=1)
    valid = positiveCount > 0

    if valid.sum() == 0:
        return features.sum() * 0.0

    meanLogProbPos = (positiveMask * logProb).sum(dim=1) / positiveCount.clamp_min(1.0)

    loss = -meanLogProbPos[valid].mean()
    return loss


def weightAlign(model: torch.nn.Module, numOldClass: int, numNewClass: int):
    if numOldClass <= 0 or numNewClass <= 0:
        return model

    with torch.no_grad():
        oldWeight = model.output.weight[:numOldClass]
        newWeight = model.output.weight[numOldClass:numOldClass + numNewClass]

        oldNorm = oldWeight.norm(dim=1).mean()
        newNorm = newWeight.norm(dim=1).mean().clamp_min(1e-8)
        gamma = oldNorm / newNorm

        model.output.weight[numOldClass:numOldClass + numNewClass].mul_(gamma)

    return model


def stageTrain_WAPCN(
    dataset: Dataset.Dataset1D, replayData: Optional[List[Tuple[torch.Tensor, int]]],
    oldModel: Optional[torch.nn.Module], newModel: torch.nn.Module, prototypes: torch.Tensor,
    epochs: int = 300, T=1, ratio=1, lr=0.001, tau=0.07,
    protoRatio=1.0, conRatio=0.05, printInfo=True
):
    if replayData is not None:
        replayDataset = Dataset.TensorHandler(replayData)
        fullDataset = Dataset.merge(dataset, replayDataset)
    else:
        fullDataset = dataset
    if printInfo:
        print(fullDataset.count())
    dataloader = fullDataset.getLoader(64)

    numClass = prototypes.shape[0]
    classPrior = getClassPrior(fullDataset, numClass)

    if oldModel is not None:
        oldModel.eval()
    newModel.train()

    ceLoss = torch.nn.CrossEntropyLoss()
    kdLoss = torch.nn.KLDivLoss(reduction="batchmean")
    optimizer = torch.optim.Adam(newModel.parameters(), lr=lr, weight_decay=5e-4)

    if GPU:
        if oldModel is not None:
            oldModel.cuda()
        newModel.cuda()
        prototypes = prototypes.cuda()
        classPrior = classPrior.cuda()
        ceLoss.cuda()
        kdLoss.cuda()

    for epoch in range(1, epochs + 1):
        correctCount, lossCount1, lossCount2, lossCount3, lossCount4 = 0, 0, 0, 0, 0
        for (feature, label) in dataloader:
            if GPU:
                (feature, label) = (feature.cuda(), label.cuda())
            optimizer.zero_grad()

            z = newModel.latent(feature)
            predict = newModel.output(z)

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

            loss3 = prototypeLoss(z, label, prototypes, classPrior, tau=tau)
            loss4 = supervisedContrastiveLoss(z, label, temperature=tau)

            loss = loss1 + ratio * loss2 + protoRatio * loss3 + conRatio * loss4
            loss.backward()
            optimizer.step()

            (_, outputType) = torch.max(predict.data, 1)
            correctCount += torch.eq(outputType, label).sum().item()
            lossCount1 += loss1.item()
            lossCount2 += loss2.item()
            lossCount3 += loss3.item()
            lossCount4 += loss4.item()

        if printInfo and epoch % 10 == 0:
            print('epoch {} correct rate: {:.2f}%'.format(epoch, 100 * correctCount / len(fullDataset)))
            print('loss: {:.3f}+{:.3f}+{:.3f}+{:.3f}'.format(
                lossCount1, lossCount2 * ratio, lossCount3 * protoRatio, lossCount4 * conRatio
            ))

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
    loadFromFile: bool = True
    outputCM: bool = True
    exemplarSize = [100]

    matrix = torch.zeros([11, 11], dtype=torch.long)
    for size in exemplarSize:
        for times in range(10):
            print(times)
            filePath = './result/model/wapcn-stdgcn-assign-{}/{}'.format(size, times)
            if not os.path.exists(filePath):
                os.makedirs(filePath)

            print("stage1 start")
            stage1model = STDGCN.STDGCN(18, 5, 5, G.degreeNorm(WR603R.getAdjMatrix()))
            featureDim = stage1model.output.in_features
            stage1prototypes = initPrototypes(5, featureDim, seed=19260817 + times)
            stage1prototypes = assignPrototypes(stage1DatasetTrain, stage1model, stage1prototypes, [0, 1, 2, 3, 4], printInfo=not loadFromFile)
            if loadFromFile:
                stage1model.load_state_dict(torch.load(os.path.join(filePath, 'stage1.pkl')))
                if GPU:
                    stage1model.cuda()
            else:
                stage1model = stageTrain_WAPCN(stage1DatasetTrain, None, None, stage1model, stage1prototypes, epochs=300)
            stage1replay = Common.selectExemplars(stage1DatasetTrain, stage1model, size, None)
            print("stage1 end")
            print('stage1 data test correct rate: {:.2f}%'.format(Common.stageTest_NMC(stage1DatasetTest, stage1model, stage1replay)))
            if not loadFromFile:
                torch.save(stage1model.state_dict(), os.path.join(filePath, 'stage1.pkl'))
            torch.cuda.empty_cache()

            print("stage2 start")
            stage2model = Common.expandModel(stage1model, 2)
            stage2prototypes = expandPrototypes(stage1prototypes, 2, seed=19260817 + times)
            stage2prototypes = assignPrototypes(stage2DatasetTrain, stage2model, stage2prototypes, [5, 6], printInfo=not loadFromFile)
            if loadFromFile:
                stage2model.load_state_dict(torch.load(os.path.join(filePath, 'stage2.pkl')))
                if GPU:
                    stage2model.cuda()
            else:
                stage2model = stageTrain_WAPCN(stage2DatasetTrain, stage1replay, stage1model, stage2model, stage2prototypes, epochs=300)
                stage2model = weightAlign(stage2model, 5, 2)
            stage2replay = Common.selectExemplars(stage2DatasetTrain, stage2model, size, stage1replay)
            print("stage2 end")
            if testPerStage:
                print('stage1 data test correct rate: {:.2f}%'.format(Common.stageTest(stage1DatasetTest, stage2model)))
                print('stage2 data test correct rate: {:.2f}%'.format(Common.stageTest(stage2DatasetTest, stage2model)))
            else:
                print('stage2 data test correct rate: {:.2f}%'.format(Common.stageTest_NMC(stage2DatasetTestAll, stage2model, stage2replay)))
            if not loadFromFile:
                torch.save(stage2model.state_dict(), os.path.join(filePath, 'stage2.pkl'))
            torch.cuda.empty_cache()

            print("stage3 start")
            stage3model = Common.expandModel(stage2model, 2)
            stage3prototypes = expandPrototypes(stage2prototypes, 2, seed=19260817 + times)
            stage3prototypes = assignPrototypes(stage3DatasetTrain, stage3model, stage3prototypes, [7, 8], printInfo=not loadFromFile)
            if loadFromFile:
                stage3model.load_state_dict(torch.load(os.path.join(filePath, 'stage3.pkl')))
                if GPU:
                    stage3model.cuda()
            else:
                stage3model = stageTrain_WAPCN(stage3DatasetTrain, stage2replay, stage2model, stage3model, stage3prototypes, epochs=300)
                stage3model = weightAlign(stage3model, 7, 2)
            stage3replay = Common.selectExemplars(stage3DatasetTrain, stage3model, size, stage2replay)
            print("stage3 end")
            if testPerStage:
                print('stage1 data test correct rate: {:.2f}%'.format(Common.stageTest(stage1DatasetTest, stage3model)))
                print('stage2 data test correct rate: {:.2f}%'.format(Common.stageTest(stage2DatasetTest, stage3model)))
                print('stage3 data test correct rate: {:.2f}%'.format(Common.stageTest(stage3DatasetTest, stage3model)))
            else:
                print('stage3 data test correct rate: {:.2f}%'.format(Common.stageTest_NMC(stage3DatasetTestAll, stage3model, stage3replay)))
            if not loadFromFile:
                torch.save(stage3model.state_dict(), os.path.join(filePath, 'stage3.pkl'))
            torch.cuda.empty_cache()

            print("stage4 start")
            stage4model = Common.expandModel(stage3model, 2)
            stage4prototypes = expandPrototypes(stage3prototypes, 2, seed=19260817 + times)
            stage4prototypes = assignPrototypes(stage4DatasetTrain, stage4model, stage4prototypes, [9, 10], printInfo=not loadFromFile)
            if loadFromFile:
                stage4model.load_state_dict(torch.load(os.path.join(filePath, 'stage4.pkl')))
                if GPU:
                    stage4model.cuda()
            else:
                stage4model = stageTrain_WAPCN(stage4DatasetTrain, stage3replay, stage3model, stage4model, stage4prototypes, epochs=300)
                stage4model = weightAlign(stage4model, 9, 2)
            stage4replay = Common.selectExemplars(stage4DatasetTrain, stage4model, size, stage3replay)
            print("stage4 end")
            if testPerStage:
                print('stage1 data test correct rate: {:.2f}%'.format(Common.stageTest(stage1DatasetTest, stage4model)))
                print('stage2 data test correct rate: {:.2f}%'.format(Common.stageTest(stage2DatasetTest, stage4model)))
                print('stage3 data test correct rate: {:.2f}%'.format(Common.stageTest(stage3DatasetTest, stage4model)))
                print('stage4 data test correct rate: {:.2f}%'.format(Common.stageTest(stage4DatasetTest, stage4model)))
            else:
                result = Common.stageTest_NMC(stage4DatasetTestAll, stage4model, stage4replay, returnCM=outputCM)
                if outputCM:
                    matrix += result[1]
                    acc = result[0]
                else:
                    acc = result
                print('stage4 data test correct rate: {:.2f}%'.format(acc))
            if not loadFromFile:
                torch.save(stage4model.state_dict(), os.path.join(filePath, 'stage4.pkl'))
            torch.cuda.empty_cache()

    if outputCM:
        print(matrix)
