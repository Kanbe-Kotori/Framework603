import copy
import torch
from typing import List, Tuple, Dict, Optional

import _3_processing.dataset.Dataset1D as Dataset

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


# through latent center of model
def selectExemplars(dataset: Dataset.Dataset1D, model: torch.nn.Module, k: int,
                    oldExemplars: Optional[List[Tuple[torch.Tensor, int]]]) -> List[Tuple[torch.Tensor, int]]:
    model.eval()

    newLabels: List[int] = dataset.getLabels()
    oldLabels = set()
    if oldExemplars is not None:
        for tensor, label in oldExemplars:
            oldLabels.add(label)

    classList = sorted(set(newLabels).union(oldLabels))
    numPerClass = k // len(classList)

    exemplarDict: Dict[int, List[torch.Tensor]] = {c: [] for c in classList}
    # if oldExemplars is not None:
    #     for tensor, label in oldExemplars:
    #         exemplarDict[label].append(tensor[:numPerClass])
    if oldExemplars is not None:
        for tensor, label in oldExemplars:
            for sample in tensor[:numPerClass]:
                exemplarDict[label].append(sample)

    dataByClass: Dict[int, torch.Tensor] = dataset.getDataByClass()
    for label in newLabels:
        if len(exemplarDict[label]) >= numPerClass:
            continue

        classData = dataByClass[label]
        if GPU:
            classData = classData.cuda()

        with torch.no_grad():
            latent = model.latent(classData)
            latent = latent / (latent.norm(dim=1, keepdim=True) + 1e-8)

        latentCenter = latent.mean(dim=0)
        latentCenter = latentCenter / latentCenter.norm()

        running_sum = torch.zeros_like(latentCenter)

        chosen = []
        for k_i in range(numPerClass):
            remain_idx = list(set(range(classData.shape[0])) - set(chosen))
            scores = []

            for idx in remain_idx:
                candidate = (running_sum + latent[idx]) / (len(chosen) + 1)
                candidate = candidate / candidate.norm()
                scores.append((candidate @ latentCenter).item())

            best_idx = remain_idx[int(torch.tensor(scores).argmax())]
            chosen.append(best_idx)
            running_sum += latent[best_idx]

        for idx in chosen:
            exemplarDict[label].append(classData[idx].cpu())

    result: List[Tuple[torch.Tensor, int]] = []
    for label in classList:
        if len(exemplarDict[label]) > 0:
            tensor = torch.stack(exemplarDict[label], dim=0)
            if tensor.ndim == 5:
                tensor = tensor.reshape([-1, tensor.shape[2], tensor.shape[3], tensor.shape[4]])
            result.append((tensor, label))

    return result


def selectExemplarsHerdingEuclidean(dataset: Dataset.Dataset1D, model: torch.nn.Module, k: int,
                                    oldExemplars: Optional[List[Tuple[torch.Tensor, int]]]) -> List[Tuple[torch.Tensor, int]]:
    model.eval()

    newLabels: List[int] = dataset.getLabels()
    oldLabels = set()
    if oldExemplars is not None:
        for tensor, label in oldExemplars:
            oldLabels.add(label)

    classList = sorted(set(newLabels).union(oldLabels))
    numPerClass = k // len(classList)

    exemplarDict: Dict[int, List[torch.Tensor]] = {c: [] for c in classList}

    if oldExemplars is not None:
        for tensor, label in oldExemplars:
            for sample in tensor[:numPerClass]:
                exemplarDict[label].append(sample)

    dataByClass: Dict[int, torch.Tensor] = dataset.getDataByClass()

    for label in newLabels:
        if len(exemplarDict[label]) >= numPerClass:
            continue

        classData = dataByClass[label]
        if GPU:
            classData = classData.cuda()

        with torch.no_grad():
            latent = model.latent(classData)
            latent = latent / (latent.norm(dim=1, keepdim=True) + 1e-8)

        latentCenter = latent.mean(dim=0)
        latentCenter = latentCenter / (latentCenter.norm() + 1e-8)

        running_sum = torch.zeros_like(latentCenter)
        chosen = []

        selectCount = min(numPerClass - len(exemplarDict[label]), classData.shape[0])

        for k_i in range(selectCount):
            best_idx = None
            best_dist = None

            for idx in range(classData.shape[0]):
                if idx in chosen:
                    continue

                candidate_mean = (running_sum + latent[idx]) / (k_i + 1)
                dist = torch.norm(latentCenter - candidate_mean, p=2).item()

                if best_dist is None or dist < best_dist:
                    best_dist = dist
                    best_idx = idx

            chosen.append(best_idx)
            running_sum += latent[best_idx]

        for idx in chosen:
            exemplarDict[label].append(classData[idx].cpu())

    result: List[Tuple[torch.Tensor, int]] = []
    for label in classList:
        if len(exemplarDict[label]) > 0:
            tensor = torch.stack(exemplarDict[label], dim=0)
            if tensor.ndim == 5:
                tensor = tensor.reshape([-1, tensor.shape[2], tensor.shape[3], tensor.shape[4]])
            result.append((tensor, label))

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


def stageTest_NMC(dataset: Dataset.Dataset1D, model: torch.nn.Module, exemplars: List[Tuple[torch.Tensor, int]]):
    dataloader = dataset.getLoader(64)

    model.eval()
    if GPU:
        model.cuda()

    class_means = {}
    for tensor, label in exemplars:
        if GPU:
            tensor = tensor.cuda()

        with torch.no_grad():
            latent = model.latent(tensor)
            latent = latent / (latent.norm(dim=1, keepdim=True) + 1e-8)

        class_means[label] = latent.mean(dim=0)
        class_means[label] = class_means[label] / class_means[label].norm()

    class_list = sorted(class_means.keys())
    proto_matrix = torch.stack([class_means[c] for c in class_list], dim=0)

    correctCount = 0
    for feature, label in dataloader:
        if GPU:
            feature = feature.cuda()

        with torch.no_grad():
            latent = model.latent(feature)
            latent = latent / (latent.norm(dim=1, keepdim=True) + 1e-8)
            sim = latent @ proto_matrix.T
            pred_idx = sim.argmax(dim=1)
            pred_labels = torch.tensor([class_list[i] for i in pred_idx])

        correctCount += (pred_labels == label).sum().item()

    return 100 * correctCount / len(dataset)

