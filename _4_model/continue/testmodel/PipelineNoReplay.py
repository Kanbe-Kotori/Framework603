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
        weight_mask = torch.ones_like(new_output.weight)
        bias_mask = torch.ones_like(new_output.bias)

        weight_mask[:numClassOld] = 0.0
        bias_mask[:numClassOld] = 0.0

        new_output.weight.register_hook(lambda grad: grad * weight_mask)
        new_output.bias.register_hook(lambda grad: grad * bias_mask)

    newModel.output = new_output
    return newModel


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
        correctCount, lossCount1, lossCount2 = 0, 0, 0
        for feature, label in dataloader:
            if GPU:
                feature, label = feature.cuda(), label.cuda()
            optimizer.zero_grad()
            predict = model(feature)
            loss1 = ceLoss(predict, label)
            # loss2 = 0 * model.block2.anchorLoss()
            # loss = loss1 + loss2
            loss1.backward()
            optimizer.step()
            _, outputType = torch.max(predict.data, 1)
            correctCount += torch.eq(outputType, label).sum().item()
            lossCount1 += loss1.item()
            # lossCount2 += loss2.item()
        if epoch % 10 == 0:
            print('epoch {} correct rate: {:.2f}%'.format(epoch, 100 * correctCount / len(fullDataset)))
            print('loss: {:.3f}+{:.3f}'.format(lossCount1, lossCount2))
        scheduler.step()

    return model


@torch.no_grad()
def calcPrototype(model: torch.nn.Module, dataset: Dataset.Dataset1D, oldDict: Optional[Dict[int, torch.Tensor]] = None) -> Dict[int, torch.Tensor]:
    model.eval()
    dataloader = dataset.getLoader(64)

    datasetDict: Dict[int, torch.Tensor] = {}
    featureCount: Dict[int, int] = {}

    if GPU:
        model.cuda()

    for feature, label in dataloader:
        if GPU:
            feature, label = feature.cuda(), label.cuda()

        latent = model.latent(feature)   # [B, D]

        for i in range(latent.size(0)):
            iLabel = int(label[i].item())
            iFeature = latent[i]

            if iLabel not in datasetDict:
                datasetDict[iLabel] = iFeature.clone()
                featureCount[iLabel] = 1
            else:
                datasetDict[iLabel] += iFeature
                featureCount[iLabel] += 1

    fullDict: Dict[int, torch.Tensor] = {}
    for label in datasetDict:
        fullDict[label] = datasetDict[label] / featureCount[label]

    if oldDict is not None:
        mergedCenters: Dict[int, torch.Tensor] = {}
        allLabels = set(oldDict.keys()) | set(fullDict.keys())
        for label in allLabels:
            if label in oldDict and label in fullDict:
                lamb = 0.2
                mergedCenters[label] = lamb * oldDict[label] + (1 - lamb) * fullDict[label]
            elif label in fullDict:
                mergedCenters[label] = fullDict[label]
            else:
                mergedCenters[label] = oldDict[label]
        return mergedCenters

    return fullDict


@torch.no_grad()
def stageTest(dataset: Dataset.Dataset1D, model: torch.nn.Module, prototype: Dict[int, torch.Tensor]):
    dataloader = dataset.getLoader(64)
    model.eval()

    protoLabels = list(prototype.keys())
    protoFeatures = torch.stack([prototype[l] for l in protoLabels])  # [C, D]

    if GPU:
        model.cuda()
        protoFeatures = protoFeatures.cuda()

    correctCount = 0

    for feature, label in dataloader:
        if GPU:
            feature, label = feature.cuda(), label.cuda()

        latent = model.latent(feature)  # [B, D]
        # latent = torch.nn.functional.normalize(latent, dim=1)
        dist = torch.cdist(latent, protoFeatures)
        nearest_idx = torch.argmin(dist, dim=1)
        pred_labels = torch.tensor(
            [protoLabels[i] for i in nearest_idx.tolist()],
            device=label.device
        )
        correctCount += torch.eq(pred_labels, label).sum().item()

    testAcc = correctCount / len(dataset)
    return 100 * testAcc


@torch.no_grad()
def stageTestWithExpertStats(dataset: Dataset.Dataset1D, model: torch.nn.Module, prototype: Dict[int, torch.Tensor]):
    dataloader = dataset.getLoader(64)
    model.eval()

    protoLabels = list(prototype.keys())
    protoFeatures = torch.stack([prototype[l] for l in protoLabels])  # [C, D]

    if GPU:
        model.cuda()
        protoFeatures = protoFeatures.cuda()

    correctCount = 0

    expert_acts = {}
    for feature, label in dataloader:
        if GPU:
            feature, label = feature.cuda(), label.cuda()

        latent, attn = model.latent(feature, returnAttn=True)  # [B, D]
        dist = torch.cdist(latent, protoFeatures)
        nearest_idx = torch.argmin(dist, dim=1)
        pred_labels = torch.tensor(
            [protoLabels[i] for i in nearest_idx.tolist()],
            device=label.device
        )
        correctCount += torch.eq(pred_labels, label).sum().item()

        for i in range(attn.size(0)):
            y = int(label[i].item())
            a = attn[i].detach().cpu()  # [K]

            if y not in expert_acts:
                expert_acts[y] = []
            expert_acts[y].append(a)

    testAcc = 100 * correctCount / len(dataset)

    stats = {}
    for y, acts in expert_acts.items():
        A = torch.stack(acts, dim=0)  # [num_samples, K]
        stats[y] = {
            "mean": A.mean(dim=0),
            "var": A.var(dim=0, unbiased=False)
        }

    print(f"\nTest accuracy: {testAcc:.2f}%")
    for cls, s in stats.items():
        print(f"class {cls}:")
        print("  mean:", [f"{x:.3f}" for x in s["mean"].squeeze().tolist()])
        print("  var :", [f"{x:.3f}" for x in s["var"].squeeze().tolist()])
    return testAcc, stats


if __name__ == '__main__':
    import Model
    import ModelNoQ
    import ModelV2
    import ModelV2NoQ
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
        filePath = '../result/model/testmodelv2_noq_moev1_minusmean2_3111_bn_eval_temp.01/{}'.format(times)
        if not os.path.exists(filePath):
            os.makedirs(filePath)

        print("stage1 start")
        stage1model = ModelV2.STDGCN_CL(18, 5, 5, 3, WR603R.getAdjMatrix())
        stage1model = stageTrain(stage1DatasetTrain, None, stage1model)
        # stage1model.load_state_dict(torch.load(os.path.join(filePath, 'stage1.pkl')))
        stage1proto = calcPrototype(stage1model, stage1DatasetTrain, None)
        print("stage1 end")
        # print('stage1 data test correct rate: {:.2f}%'.format(stageTest(stage1DatasetTest, stage1model, stage1proto)))
        stageTestWithExpertStats(stage1DatasetTest, stage1model, stage1proto)
        torch.save(stage1model.state_dict(), os.path.join(filePath, 'stage1.pkl'))

        print("stage2 start")
        stage2model = expandModel(stage1model, 2)
        stage2model.addExperts(1)
        stage2model.freezeForIncremental()
        stage2model = stageTrain(stage2DatasetTrain, None, stage2model, epochs=100)
        # stage2model.load_state_dict(torch.load(os.path.join(filePath, 'stage2.pkl')))
        stage2proto = calcPrototype(stage2model, stage2DatasetTrain, stage1proto)
        print("stage2 end")
        # print('stage1 data test correct rate: {:.2f}%'.format(stageTest(stage1DatasetTest, stage2model, stage2proto)))
        # print('stage2 data test correct rate: {:.2f}%'.format(stageTest(stage2DatasetTest, stage2model, stage2proto)))
        stageTestWithExpertStats(stage1DatasetTest, stage2model, stage2proto)
        stageTestWithExpertStats(stage2DatasetTest, stage2model, stage2proto)
        torch.save(stage2model.state_dict(), os.path.join(filePath, 'stage2.pkl'))

        print("stage3 start")
        stage3model = expandModel(stage2model, 2)
        stage3model.addExperts(1)
        stage3model.freezeForIncremental()
        stage3model = stageTrain(stage3DatasetTrain, None, stage3model, epochs=100)
        # stage3model.load_state_dict(torch.load(os.path.join(filePath, 'stage3.pkl')))
        stage3proto = calcPrototype(stage3model, stage3DatasetTrain, stage2proto)
        print("stage3 end")
        # print('stage1 data test correct rate: {:.2f}%'.format(stageTest(stage1DatasetTest, stage3model, stage3proto)))
        # print('stage2 data test correct rate: {:.2f}%'.format(stageTest(stage2DatasetTest, stage3model, stage3proto)))
        # print('stage3 data test correct rate: {:.2f}%'.format(stageTest(stage3DatasetTest, stage3model, stage3proto)))
        stageTestWithExpertStats(stage1DatasetTest, stage3model, stage3proto)
        stageTestWithExpertStats(stage2DatasetTest, stage3model, stage3proto)
        stageTestWithExpertStats(stage3DatasetTest, stage3model, stage3proto)
        torch.save(stage3model.state_dict(), os.path.join(filePath, 'stage3.pkl'))

        print("stage4 start")
        stage4model = expandModel(stage3model, 2)
        stage4model.addExperts(1)
        stage4model.freezeForIncremental()
        stage4model = stageTrain(stage4DatasetTrain, None, stage4model, epochs=100)
        # stage4model.load_state_dict(torch.load(os.path.join(filePath, 'stage4.pkl')))
        stage4proto = calcPrototype(stage4model, stage4DatasetTrain, stage3proto)
        print("stage4 end")
        # print('stage1 data test correct rate: {:.2f}%'.format(stageTest(stage1DatasetTest, stage4model, stage4proto)))
        # print('stage2 data test correct rate: {:.2f}%'.format(stageTest(stage2DatasetTest, stage4model, stage4proto)))
        # print('stage3 data test correct rate: {:.2f}%'.format(stageTest(stage3DatasetTest, stage4model, stage4proto)))
        # print('stage4 data test correct rate: {:.2f}%'.format(stageTest(stage4DatasetTest, stage4model, stage4proto)))
        stageTestWithExpertStats(stage1DatasetTest, stage4model, stage4proto)
        stageTestWithExpertStats(stage2DatasetTest, stage4model, stage4proto)
        stageTestWithExpertStats(stage3DatasetTest, stage4model, stage4proto)
        stageTestWithExpertStats(stage4DatasetTest, stage4model, stage4proto)
        torch.save(stage4model.state_dict(), os.path.join(filePath, 'stage4.pkl'))
