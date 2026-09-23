import os
import copy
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


class RESNFTForward:
    def __init__(self, model: torch.nn.Module):
        self.model = model
        self.embedding = None
        self.classifier = self.__findLastLinear()
        self.hook = self.classifier.register_forward_hook(self.__saveEmbedding)

    def __findLastLinear(self):
        lastLinear = None
        for module in self.model.modules():
            if isinstance(module, torch.nn.Linear):
                lastLinear = module
        if lastLinear is None:
            raise RuntimeError("No Linear classifier is found in the model.")
        return lastLinear

    def __saveEmbedding(self, module, input, output):
        self.embedding = input[0]

    def __call__(self, feature: torch.Tensor):
        self.model(feature)
        return self.fromEmbedding(self.embedding)

    def fromEmbedding(self, embedding: torch.Tensor):
        feature = F.normalize(embedding, dim=1)
        weight = F.normalize(self.classifier.weight, dim=1)
        return F.linear(feature, weight)

    def close(self):
        self.hook.remove()


def __maskedLogits(logits: torch.Tensor, index: torch.Tensor):
    result = logits.clone()
    result[torch.arange(index.shape[0], device=index.device), index] = -1e9
    return result


def __virtualLoss(
    logits: torch.Tensor, label: torch.Tensor, knownClassCount: int, totalClassCount: int,
    mu=0.25
):
    L1 = F.cross_entropy(logits[:, :totalClassCount], label)

    if knownClassCount >= totalClassCount:
        return L1

    with torch.no_grad():
        virtualLogits = logits[:, knownClassCount:totalClassCount]
        virtualLabel = torch.argmax(virtualLogits, dim=1) + knownClassCount

    masked = __maskedLogits(logits[:, :totalClassCount], label)
    L2 = F.cross_entropy(masked, virtualLabel)

    return L1 + mu * L2


def __mixupLoss(
    handler: RESNFTForward, embedding: torch.Tensor, label: torch.Tensor,
    knownClassCount: int, totalClassCount: int, mu=0.25
):
    if knownClassCount >= totalClassCount:
        return torch.zeros([], device=embedding.device)

    index = torch.randperm(embedding.shape[0], device=embedding.device)
    mixedMask = label != label[index]

    if not mixedMask.any():
        return torch.zeros([], device=embedding.device)

    embeddingA = embedding[mixedMask]
    embeddingB = embedding[index][mixedMask]

    alpha = torch.distributions.Beta(1.0, 1.0).sample([embeddingA.shape[0], 1]).to(embedding.device)
    mixedEmbedding = alpha * embeddingA + (1 - alpha) * embeddingB

    logits = handler.fromEmbedding(mixedEmbedding)

    with torch.no_grad():
        virtualLabel = torch.argmax(logits[:, knownClassCount:totalClassCount], dim=1) + knownClassCount
        knownLabel = torch.argmax(logits[:, :knownClassCount], dim=1)

    L3 = F.cross_entropy(logits[:, :totalClassCount], virtualLabel)

    masked = __maskedLogits(logits[:, :totalClassCount], virtualLabel)
    L4 = F.cross_entropy(masked, knownLabel)

    return L3 + mu * L4


def __distillLoss(
    oldLogits: torch.Tensor, newLogits: torch.Tensor, oldClassCount: int
):
    oldProb = F.softmax(oldLogits[:, :oldClassCount], dim=1)
    newLogProb = F.log_softmax(newLogits[:, :oldClassCount], dim=1)
    return -(oldProb * newLogProb).sum(dim=1).mean()


def stageTrain_RESNFT(
    dataset: Dataset.Dataset1D, oldModel: Optional[torch.nn.Module], newModel: torch.nn.Module,
    oldClassCount: Optional[int], knownClassCount: int, totalClassCount: int, epochs: int = 300,
    rho=0.5, mu=0.25, lr=0.001, printInfo=True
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

    newHandler = RESNFTForward(newModel)
    oldHandler = RESNFTForward(oldModel) if oldModel is not None else None

    for epoch in range(1, epochs + 1):
        correctCount, lossCount = 0, 0
        for (feature, label) in dataloader:
            if GPU:
                (feature, label) = (feature.cuda(), label.cuda())

            optimizer.zero_grad()

            predict = newHandler(feature)

            virtualLoss = __virtualLoss(predict, label, knownClassCount, totalClassCount, mu)
            mixupLoss = __mixupLoss(newHandler, newHandler.embedding, label, knownClassCount, totalClassCount, mu)

            if oldModel is not None and oldClassCount is not None:
                with torch.no_grad():
                    oldPredict = oldHandler(feature).detach()

                kdLoss = __distillLoss(oldPredict, predict, oldClassCount)
                loss = rho * (virtualLoss + mixupLoss) + (1 - rho) * kdLoss
            else:
                loss = virtualLoss + mixupLoss

            loss.backward()
            optimizer.step()

            (_, outputType) = torch.max(predict[:, :knownClassCount].data, 1)
            correctCount += torch.eq(outputType, label).sum().item()
            lossCount += loss.item()

        if printInfo and epoch % 10 == 0:
            print('epoch {} correct rate: {:.2f}%'.format(epoch, 100 * correctCount / len(dataset)))
            print('loss: {:.3f}'.format(lossCount))

    newHandler.close()
    if oldHandler is not None:
        oldHandler.close()

    return newModel


def stageTest_RESNFT(
    dataset: Dataset.Dataset1D, model: torch.nn.Module, knownClassCount: int,
    returnCM=False
):
    dataloader = dataset.getLoader(64)

    model.eval()
    handler = RESNFTForward(model)

    correctCount = 0
    matrix = torch.zeros([knownClassCount, knownClassCount], dtype=torch.long)

    if GPU:
        model.cuda()

    with torch.no_grad():
        for (feature, label) in dataloader:
            if GPU:
                (feature, label) = (feature.cuda(), label.cuda())

            predict = handler(feature)
            (_, outputType) = torch.max(predict[:, :knownClassCount].data, 1)

            correctCount += torch.eq(outputType, label).sum().item()

            if returnCM:
                for i in range(label.shape[0]):
                    matrix[label[i].item(), outputType[i].item()] += 1

    handler.close()

    acc = 100 * correctCount / len(dataset)
    if returnCM:
        return acc, matrix
    else:
        return acc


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

    totalClassCount = 11
    stage1ClassCount = 5
    stage2ClassCount = 7
    stage3ClassCount = 9
    stage4ClassCount = 11

    matrix = torch.zeros([11, 11], dtype=torch.long)
    for times in range(10):
        print(times)
        filePath = './result/model/RESNFT/{}'.format(times)
        if not os.path.exists(filePath):
            os.makedirs(filePath)

        print("stage1 start")
        stage1model = STDGCN.STDGCN(18, totalClassCount, totalClassCount, G.degreeNorm(WR603R.getAdjMatrix()))
        if loadFromFile:
            stage1model.load_state_dict(torch.load(os.path.join(filePath, 'stage1.pkl')))
            if GPU:
                stage1model.cuda()
        else:
            stage1model = stageTrain_RESNFT(
                stage1DatasetTrain, None, stage1model, None,
                stage1ClassCount, totalClassCount, epochs=300
            )
        print("stage1 end")
        print('stage1 data test correct rate: {:.2f}%'.format(stageTest_RESNFT(stage1DatasetTest, stage1model, stage1ClassCount)))
        if not loadFromFile:
            torch.save(stage1model.state_dict(), os.path.join(filePath, 'stage1.pkl'))
        torch.cuda.empty_cache()

        print("stage2 start")
        stage2model = copy.deepcopy(stage1model)
        if loadFromFile:
            stage2model.load_state_dict(torch.load(os.path.join(filePath, 'stage2.pkl')))
            if GPU:
                stage2model.cuda()
        else:
            stage2model = stageTrain_RESNFT(
                stage2DatasetTrain, stage1model, stage2model, stage1ClassCount,
                stage2ClassCount, totalClassCount, epochs=300
            )
        print("stage2 end")
        if testPerStage:
            print('stage1 data test correct rate: {:.2f}%'.format(stageTest_RESNFT(stage1DatasetTest, stage2model, stage2ClassCount)))
            print('stage2 data test correct rate: {:.2f}%'.format(stageTest_RESNFT(stage2DatasetTest, stage2model, stage2ClassCount)))
        else:
            print('stage2 data test correct rate: {:.2f}%'.format(stageTest_RESNFT(stage2DatasetTestAll, stage2model, stage2ClassCount)))
        if not loadFromFile:
            torch.save(stage2model.state_dict(), os.path.join(filePath, 'stage2.pkl'))
        torch.cuda.empty_cache()

        print("stage3 start")
        stage3model = copy.deepcopy(stage2model)
        if loadFromFile:
            stage3model.load_state_dict(torch.load(os.path.join(filePath, 'stage3.pkl')))
            if GPU:
                stage3model.cuda()
        else:
            stage3model = stageTrain_RESNFT(
                stage3DatasetTrain, stage2model, stage3model, stage2ClassCount,
                stage3ClassCount, totalClassCount, epochs=300
            )
        print("stage3 end")
        if testPerStage:
            print('stage1 data test correct rate: {:.2f}%'.format(stageTest_RESNFT(stage1DatasetTest, stage3model, stage3ClassCount)))
            print('stage2 data test correct rate: {:.2f}%'.format(stageTest_RESNFT(stage2DatasetTest, stage3model, stage3ClassCount)))
            print('stage3 data test correct rate: {:.2f}%'.format(stageTest_RESNFT(stage3DatasetTest, stage3model, stage3ClassCount)))
        else:
            print('stage3 data test correct rate: {:.2f}%'.format(stageTest_RESNFT(stage3DatasetTestAll, stage3model, stage3ClassCount)))
        if not loadFromFile:
            torch.save(stage3model.state_dict(), os.path.join(filePath, 'stage3.pkl'))
        torch.cuda.empty_cache()

        print("stage4 start")
        stage4model = copy.deepcopy(stage3model)
        if loadFromFile:
            stage4model.load_state_dict(torch.load(os.path.join(filePath, 'stage4.pkl')))
            if GPU:
                stage4model.cuda()
        else:
            stage4model = stageTrain_RESNFT(
                stage4DatasetTrain, stage3model, stage4model, stage3ClassCount,
                stage4ClassCount, totalClassCount, epochs=300
            )
        print("stage4 end")
        if testPerStage:
            print('stage1 data test correct rate: {:.2f}%'.format(stageTest_RESNFT(stage1DatasetTest, stage4model, stage4ClassCount)))
            print('stage2 data test correct rate: {:.2f}%'.format(stageTest_RESNFT(stage2DatasetTest, stage4model, stage4ClassCount)))
            print('stage3 data test correct rate: {:.2f}%'.format(stageTest_RESNFT(stage3DatasetTest, stage4model, stage4ClassCount)))
            print('stage4 data test correct rate: {:.2f}%'.format(stageTest_RESNFT(stage4DatasetTest, stage4model, stage4ClassCount)))
        else:
            result = stageTest_RESNFT(stage4DatasetTestAll, stage4model, stage4ClassCount, returnCM=outputCM)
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
