import os
import copy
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


class PrototypeSTDGCN(torch.nn.Module):
    def __init__(
        self, backbone: torch.nn.Module, numClass: int,
        oldPrototype: Optional[torch.Tensor] = None
    ):
        super().__init__()
        self.backbone = backbone

        if oldPrototype is None:
            featureDim = backbone.output.in_features
            self.oldPrototype = None
            self.newPrototype = torch.nn.Parameter(torch.empty(numClass, featureDim))
        else:
            self.oldPrototype = torch.nn.Parameter(oldPrototype.clone().detach())
            featureDim = oldPrototype.shape[1]
            self.newPrototype = torch.nn.Parameter(torch.empty(numClass, featureDim))

        torch.nn.init.normal_(self.newPrototype, mean=0.0, std=0.02)

    def latent(self, x: torch.Tensor):
        feature = self.backbone.latent(x)
        if feature.ndim > 2:
            feature = torch.flatten(feature, start_dim=1)
        return feature

    def prototypes(self):
        if self.oldPrototype is None:
            return self.newPrototype
        return torch.cat([self.oldPrototype, self.newPrototype], dim=0)

    def forward(self, x: torch.Tensor):
        feature = self.latent(x)
        prototype = self.prototypes()
        distance = torch.cdist(feature, prototype, p=2).pow(2)
        return -distance


def expandPrototypeModel(oldModel: PrototypeSTDGCN, n: int):
    backbone = copy.deepcopy(oldModel.backbone)
    prototype = oldModel.prototypes().detach().cpu()
    return PrototypeSTDGCN(backbone, n, prototype)


def prototypeLoss(
    model: PrototypeSTDGCN, feature: torch.Tensor, label: torch.Tensor,
    alpha: float = 0.1, beta: float = 0.001, delta: float = 0.1
):
    prototype = model.prototypes()
    distance = torch.cdist(feature, prototype, p=2).pow(2)

    logits = -distance
    dmlLoss = torch.nn.functional.cross_entropy(logits, label)

    batchIndex = torch.arange(feature.shape[0], device=feature.device)
    intraDistance = distance[batchIndex, label]

    mask = torch.ones_like(distance, dtype=torch.bool)
    mask[batchIndex, label] = False
    interDistance = distance.masked_fill(~mask, float("inf")).min(dim=1)[0]

    iilLoss = torch.sigmoid(delta * (intraDistance - interDistance)).mean()
    plLoss = intraDistance.mean()

    loss = dmlLoss + alpha * iilLoss + beta * plLoss
    return loss, dmlLoss, iilLoss, plLoss


def stageTrain_PLFIFD(
    dataset: Dataset.Dataset1D, model: PrototypeSTDGCN, epochs: int = 300,
    lr: float = 0.001, lrBackbone: float = 0.0001, lrOldPrototype: float = 0.0001,
    alpha: float = 0.1, beta: float = 0.001, delta: float = 0.1,
    printInfo: bool = False
):
    dataloader = dataset.getLoader(64)
    model.train()

    paramGroups = []
    if model.oldPrototype is None:
        paramGroups.append({"params": model.backbone.parameters(), "lr": lr})
        paramGroups.append({"params": [model.newPrototype], "lr": lr})
    else:
        paramGroups.append({"params": model.backbone.parameters(), "lr": lrBackbone})
        paramGroups.append({"params": [model.oldPrototype], "lr": lrOldPrototype})
        paramGroups.append({"params": [model.newPrototype], "lr": lr})

    optimizer = torch.optim.Adam(paramGroups, weight_decay=5e-4)
    scheduler = torch.optim.lr_scheduler.MultiStepLR(
        optimizer, [int(epochs * 0.25), int(epochs * 0.5), int(epochs * 0.75)], gamma=0.5
    )

    if GPU:
        model.cuda()

    for epoch in range(1, epochs + 1):
        correctCount, lossCount, dmlCount, iilCount, plCount = 0, 0, 0, 0, 0

        for (feature, label) in dataloader:
            if GPU:
                (feature, label) = (feature.cuda(), label.cuda())

            optimizer.zero_grad()

            latent = model.latent(feature)
            predict = -torch.cdist(latent, model.prototypes(), p=2).pow(2)

            loss, dmlLoss, iilLoss, plLoss = prototypeLoss(
                model, latent, label, alpha=alpha, beta=beta, delta=delta
            )

            loss.backward()
            optimizer.step()

            (_, outputType) = torch.max(predict.data, 1)
            correctCount += torch.eq(outputType, label).sum().item()
            lossCount += loss.item()
            dmlCount += dmlLoss.item()
            iilCount += iilLoss.item()
            plCount += plLoss.item()

        if printInfo and epoch % 10 == 0:
            print('epoch {} correct rate: {:.2f}%'.format(epoch, 100 * correctCount / len(dataset)))
            print('loss: {:.3f} = {:.3f}+{:.3f}+{:.3f}'.format(lossCount, dmlCount, alpha * iilCount, beta * plCount))

        scheduler.step()

    return model


def stageTest_PLFIFD(dataset: Dataset.Dataset1D, model: PrototypeSTDGCN):
    dataloader = dataset.getLoader(64)

    model.eval()
    if GPU:
        model.cuda()

    correctCount = 0
    for (feature, label) in dataloader:
        if GPU:
            (feature, label) = (feature.cuda(), label.cuda())

        with torch.no_grad():
            predict = model(feature)
            (_, outputType) = torch.max(predict.data, 1)

        correctCount += torch.eq(outputType.cpu(), label.cpu()).sum().item()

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
    loadFromFile: bool = False

    for times in range(10):
        print(times)
        filePath = './result/model/plfifd-stdgcn/{}'.format(times)
        if not os.path.exists(filePath):
            os.makedirs(filePath)

        print("stage1 start")
        stage1Backbone = STDGCN.STDGCN(18, 5, 5, G.degreeNorm(WR603R.getAdjMatrix()))
        stage1model = PrototypeSTDGCN(stage1Backbone, 5)
        if loadFromFile:
            stage1model.load_state_dict(torch.load(os.path.join(filePath, 'stage1.pkl')))
            if GPU:
                stage1model.cuda()
        else:
            stage1model = stageTrain_PLFIFD(stage1DatasetTrain, stage1model, epochs=300, lr=0.001)
        print("stage1 end")
        print('stage1 data test correct rate: {:.2f}%'.format(stageTest_PLFIFD(stage1DatasetTest, stage1model)))
        if not loadFromFile:
            torch.save(stage1model.state_dict(), os.path.join(filePath, 'stage1.pkl'))
        torch.cuda.empty_cache()

        print("stage2 start")
        stage2model = expandPrototypeModel(stage1model, 2)
        if loadFromFile:
            stage2model.load_state_dict(torch.load(os.path.join(filePath, 'stage2.pkl')))
            if GPU:
                stage2model.cuda()
        else:
            stage2model = stageTrain_PLFIFD(stage2DatasetTrain, stage2model, epochs=100, lr=0.001)
        print("stage2 end")
        if testPerStage:
            print('stage1 data test correct rate: {:.2f}%'.format(stageTest_PLFIFD(stage1DatasetTest, stage2model)))
            print('stage2 data test correct rate: {:.2f}%'.format(stageTest_PLFIFD(stage2DatasetTest, stage2model)))
        else:
            print('stage2 data test correct rate: {:.2f}%'.format(stageTest_PLFIFD(stage2DatasetTestAll, stage2model)))
        if not loadFromFile:
            torch.save(stage2model.state_dict(), os.path.join(filePath, 'stage2.pkl'))
        torch.cuda.empty_cache()

        print("stage3 start")
        stage3model = expandPrototypeModel(stage2model, 2)
        if loadFromFile:
            stage3model.load_state_dict(torch.load(os.path.join(filePath, 'stage3.pkl')))
            if GPU:
                stage3model.cuda()
        else:
            stage3model = stageTrain_PLFIFD(stage3DatasetTrain, stage3model, epochs=100, lr=0.001)
        print("stage3 end")
        if testPerStage:
            print('stage1 data test correct rate: {:.2f}%'.format(stageTest_PLFIFD(stage1DatasetTest, stage3model)))
            print('stage2 data test correct rate: {:.2f}%'.format(stageTest_PLFIFD(stage2DatasetTest, stage3model)))
            print('stage3 data test correct rate: {:.2f}%'.format(stageTest_PLFIFD(stage3DatasetTest, stage3model)))
        else:
            print('stage3 data test correct rate: {:.2f}%'.format(stageTest_PLFIFD(stage3DatasetTestAll, stage3model)))
        if not loadFromFile:
            torch.save(stage3model.state_dict(), os.path.join(filePath, 'stage3.pkl'))
        torch.cuda.empty_cache()

        print("stage4 start")
        stage4model = expandPrototypeModel(stage3model, 2)
        if loadFromFile:
            stage4model.load_state_dict(torch.load(os.path.join(filePath, 'stage4.pkl')))
            if GPU:
                stage4model.cuda()
        else:
            stage4model = stageTrain_PLFIFD(stage4DatasetTrain, stage4model, epochs=100, lr=0.001)
        print("stage4 end")
        if testPerStage:
            print('stage1 data test correct rate: {:.2f}%'.format(stageTest_PLFIFD(stage1DatasetTest, stage4model)))
            print('stage2 data test correct rate: {:.2f}%'.format(stageTest_PLFIFD(stage2DatasetTest, stage4model)))
            print('stage3 data test correct rate: {:.2f}%'.format(stageTest_PLFIFD(stage3DatasetTest, stage4model)))
            print('stage4 data test correct rate: {:.2f}%'.format(stageTest_PLFIFD(stage4DatasetTest, stage4model)))
        else:
            print('stage4 data test correct rate: {:.2f}%'.format(stageTest_PLFIFD(stage4DatasetTestAll, stage4model)))
        if not loadFromFile:
            torch.save(stage4model.state_dict(), os.path.join(filePath, 'stage4.pkl'))
        torch.cuda.empty_cache()