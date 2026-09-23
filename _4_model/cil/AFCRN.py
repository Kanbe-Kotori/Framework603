import os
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


class AFCRNForward:
    def __init__(self, model: torch.nn.Module):
        self.model = model
        self.feature = None
        self.classifier = self.model.output
        self.hook = self.classifier.register_forward_hook(self.__saveFeature)

    def __saveFeature(self, module, input, output):
        self.feature = input[0]

    def __call__(self, feature: torch.Tensor):
        return self.model(feature)

    def fromFeature(self, feature: torch.Tensor):
        return self.classifier(feature)

    def close(self):
        self.hook.remove()


def __featureDriftLoss(
    newFeature: torch.Tensor, oldFeature: torch.Tensor,
    empiricalMatrix: Optional[torch.Tensor], betaE=10, gamma=0.1
):
    if empiricalMatrix is None:
        return torch.zeros([], device=newFeature.device)

    diff = newFeature - oldFeature
    dim = diff.shape[1]

    matrix = betaE * empiricalMatrix.to(diff.device) + gamma * torch.eye(dim, device=diff.device)
    loss = torch.sum((diff @ matrix) * diff, dim=1).mean()

    return loss


def __sampleGaussianPrototypes(
    prototypes: Optional[Dict[int, Tuple[torch.Tensor, torch.Tensor]]],
    sampleCount: int, device: torch.device
):
    if prototypes is None or len(prototypes) == 0:
        return None, None

    featureList = []
    labelList = []

    for label, (mean, std) in prototypes.items():
        mean = mean.to(device)
        std = std.to(device)

        eps = torch.randn(sampleCount, mean.shape[0], device=device)
        feature = mean.unsqueeze(0) + eps * std.unsqueeze(0)

        featureList.append(feature)
        labelList.append(torch.full([sampleCount], label, dtype=torch.long, device=device))

    featureList = torch.cat(featureList, dim=0)
    labelList = torch.cat(labelList, dim=0)

    return featureList, labelList


def __asymmetricCrossEntropyLoss(
    handler: AFCRNForward, feature: torch.Tensor, label: torch.Tensor,
    prototypes: Optional[Dict[int, Tuple[torch.Tensor, torch.Tensor]]],
    classCount: int, prototypeSampleCount=2
):
    predict = handler.fromFeature(feature)
    lossA = F.cross_entropy(predict[:, :classCount], label)

    prototypeFeature, prototypeLabel = __sampleGaussianPrototypes(
        prototypes, prototypeSampleCount, feature.device
    )

    if prototypeFeature is None:
        return lossA

    prototypePredict = handler.fromFeature(prototypeFeature)
    currentPredict = handler.fromFeature(feature)

    allPredict = torch.cat([
        prototypePredict[:, :classCount],
        currentPredict[:, :classCount]
    ], dim=0)

    allLabel = torch.cat([
        prototypeLabel,
        label
    ], dim=0)

    lossB = F.cross_entropy(allPredict, allLabel)

    return lossA + lossB


def stageTrain_AFCRN(
    dataset: Dataset.Dataset1D, oldModel: Optional[torch.nn.Module], newModel: torch.nn.Module,
    prototypes: Optional[Dict[int, Tuple[torch.Tensor, torch.Tensor]]],
    empiricalMatrix: Optional[torch.Tensor], classCount: int, epochs: int = 300,
    betaE=10, gamma=0.1, lr=0.001, printInfo=True
):
    if printInfo:
        print(dataset.count())
    dataloader = dataset.getLoader(64)

    if oldModel is not None:
        oldModel.eval()
    newModel.train()

    optimizer = torch.optim.Adam(newModel.parameters(), lr=lr, weight_decay=5e-4)

    if GPU:
        if oldModel is not None:
            oldModel.cuda()
        newModel.cuda()

    newHandler = AFCRNForward(newModel)
    oldHandler = AFCRNForward(oldModel) if oldModel is not None else None

    for epoch in range(1, epochs + 1):
        correctCount, lossCount = 0, 0
        for (feature, label) in dataloader:
            if GPU:
                (feature, label) = (feature.cuda(), label.cuda())

            optimizer.zero_grad()

            predict = newHandler(feature)
            newFeature = newHandler.feature

            loss = __asymmetricCrossEntropyLoss(
                newHandler, newFeature, label, prototypes, classCount
            )

            if oldModel is not None:
                with torch.no_grad():
                    oldHandler(feature)
                    oldFeature = oldHandler.feature.detach()

                loss += __featureDriftLoss(
                    newFeature, oldFeature, empiricalMatrix, betaE, gamma
                )

            loss.backward()
            optimizer.step()

            (_, outputType) = torch.max(predict[:, :classCount].data, 1)
            correctCount += torch.eq(outputType, label).sum().item()
            lossCount += loss.item()

        if printInfo and epoch % 10 == 0:
            print('epoch {} correct rate: {:.2f}%'.format(epoch, 100 * correctCount / len(dataset)))
            print('loss: {:.3f}'.format(lossCount))

    newHandler.close()
    if oldHandler is not None:
        oldHandler.close()

    return newModel


def updateGaussianPrototypes(
    oldPrototypes: Optional[Dict[int, Tuple[torch.Tensor, torch.Tensor]]],
    dataset: Dataset.Dataset1D, model: torch.nn.Module, classCount: int
):
    if oldPrototypes is None:
        prototypes = {}
    else:
        prototypes = dict(oldPrototypes)

    dataloader = dataset.getLoader(64)
    model.eval()

    if GPU:
        model.cuda()

    handler = AFCRNForward(model)
    featureDict: Dict[int, List[torch.Tensor]] = {}

    with torch.no_grad():
        for (feature, label) in dataloader:
            if GPU:
                (feature, label) = (feature.cuda(), label.cuda())

            handler(feature)
            outputFeature = handler.feature.detach().cpu()

            for i in range(label.shape[0]):
                key = label[i].item()
                if key not in featureDict:
                    featureDict[key] = []
                featureDict[key].append(outputFeature[i])

    for label, featureList in featureDict.items():
        if label >= classCount:
            continue

        featureTensor = torch.stack(featureList, dim=0)
        mean = torch.mean(featureTensor, dim=0)

        if featureTensor.shape[0] > 1:
            std = torch.std(featureTensor, dim=0, unbiased=False)
        else:
            std = torch.zeros_like(mean)

        std = torch.clamp(std, min=1e-6)
        prototypes[label] = (mean, std)

    handler.close()

    return prototypes


def updateEmpiricalFeatureMatrix(
    dataset: Dataset.Dataset1D, model: torch.nn.Module, classCount: int
):
    dataloader = dataset.getLoader(64)
    model.eval()

    if GPU:
        model.cuda()

    handler = AFCRNForward(model)

    matrix = None
    sampleCount = 0

    with torch.no_grad():
        for (feature, label) in dataloader:
            if GPU:
                feature = feature.cuda()

            predict = handler(feature)
            probability = F.softmax(predict[:, :classCount], dim=1)

            weight = handler.classifier.weight[:classCount]
            weight = weight.to(probability.device)

            weightedMean = probability @ weight
            diff = weight.unsqueeze(0) - weightedMean.unsqueeze(1)

            localMatrix = torch.einsum('bc,bcd,bce->de', probability, diff, diff)

            if matrix is None:
                matrix = localMatrix.detach().cpu()
            else:
                matrix += localMatrix.detach().cpu()

            sampleCount += feature.shape[0]

    handler.close()

    if matrix is None:
        return None

    return matrix / sampleCount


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

    matrix = torch.zeros([11, 11], dtype=torch.long)
    for times in range(10):
        print(times)
        filePath = './result/model/AFCRN/{}'.format(times)
        if not os.path.exists(filePath):
            os.makedirs(filePath)

        prototypes = None
        empiricalMatrix = None

        print("stage1 start")
        stage1model = STDGCN.STDGCN(18, 5, 5, G.degreeNorm(WR603R.getAdjMatrix()))
        if loadFromFile:
            stage1model.load_state_dict(torch.load(os.path.join(filePath, 'stage1.pkl')))
            if GPU:
                stage1model.cuda()
        else:
            stage1model = stageTrain_AFCRN(
                stage1DatasetTrain, None, stage1model,
                None, None, 5, epochs=300
            )
        prototypes = updateGaussianPrototypes(None, stage1DatasetTrain, stage1model, 5)
        empiricalMatrix = updateEmpiricalFeatureMatrix(stage1DatasetTrain, stage1model, 5)
        print("stage1 end")
        print('stage1 data test correct rate: {:.2f}%'.format(Common.stageTest(stage1DatasetTest, stage1model)))
        if not loadFromFile:
            torch.save(stage1model.state_dict(), os.path.join(filePath, 'stage1.pkl'))
        torch.cuda.empty_cache()

        print("stage2 start")
        stage2model = Common.expandModel(stage1model, 2)
        if loadFromFile:
            stage2model.load_state_dict(torch.load(os.path.join(filePath, 'stage2.pkl')))
            if GPU:
                stage2model.cuda()
        else:
            stage2model = stageTrain_AFCRN(
                stage2DatasetTrain, stage1model, stage2model,
                prototypes, empiricalMatrix, 7, epochs=300
            )
        prototypes = updateGaussianPrototypes(prototypes, stage2DatasetTrain, stage2model, 7)
        empiricalMatrix = updateEmpiricalFeatureMatrix(stage2DatasetTrain, stage2model, 7)
        print("stage2 end")
        if testPerStage:
            print('stage1 data test correct rate: {:.2f}%'.format(Common.stageTest(stage1DatasetTest, stage2model)))
            print('stage2 data test correct rate: {:.2f}%'.format(Common.stageTest(stage2DatasetTest, stage2model)))
        else:
            print('stage2 data test correct rate: {:.2f}%'.format(Common.stageTest(stage2DatasetTestAll, stage2model)))
        if not loadFromFile:
            torch.save(stage2model.state_dict(), os.path.join(filePath, 'stage2.pkl'))
        torch.cuda.empty_cache()

        print("stage3 start")
        stage3model = Common.expandModel(stage2model, 2)
        if loadFromFile:
            stage3model.load_state_dict(torch.load(os.path.join(filePath, 'stage3.pkl')))
            if GPU:
                stage3model.cuda()
        else:
            stage3model = stageTrain_AFCRN(
                stage3DatasetTrain, stage2model, stage3model,
                prototypes, empiricalMatrix, 9, epochs=300
            )
        prototypes = updateGaussianPrototypes(prototypes, stage3DatasetTrain, stage3model, 9)
        empiricalMatrix = updateEmpiricalFeatureMatrix(stage3DatasetTrain, stage3model, 9)
        print("stage3 end")
        if testPerStage:
            print('stage1 data test correct rate: {:.2f}%'.format(Common.stageTest(stage1DatasetTest, stage3model)))
            print('stage2 data test correct rate: {:.2f}%'.format(Common.stageTest(stage2DatasetTest, stage3model)))
            print('stage3 data test correct rate: {:.2f}%'.format(Common.stageTest(stage3DatasetTest, stage3model)))
        else:
            print('stage3 data test correct rate: {:.2f}%'.format(Common.stageTest(stage3DatasetTestAll, stage3model)))
        if not loadFromFile:
            torch.save(stage3model.state_dict(), os.path.join(filePath, 'stage3.pkl'))
        torch.cuda.empty_cache()

        print("stage4 start")
        stage4model = Common.expandModel(stage3model, 2)
        if loadFromFile:
            stage4model.load_state_dict(torch.load(os.path.join(filePath, 'stage4.pkl')))
            if GPU:
                stage4model.cuda()
        else:
            stage4model = stageTrain_AFCRN(
                stage4DatasetTrain, stage3model, stage4model,
                prototypes, empiricalMatrix, 11, epochs=300
            )
        prototypes = updateGaussianPrototypes(prototypes, stage4DatasetTrain, stage4model, 11)
        empiricalMatrix = updateEmpiricalFeatureMatrix(stage4DatasetTrain, stage4model, 11)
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
        torch.cuda.empty_cache()

    if outputCM:
        print(matrix)
