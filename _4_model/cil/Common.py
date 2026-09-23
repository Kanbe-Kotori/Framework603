import copy
import torch
import os
import warnings
from datetime import datetime
import numpy
import matplotlib.pyplot as plt
from sklearn.manifold import TSNE

from typing import List, Tuple, Dict, Optional

import _3_processing.dataset.Dataset1D as Dataset
import _7_visualization.ConfusionMatrix as CM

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


def stageTest(dataset: Dataset.Dataset1D, model: torch.nn.Module, returnCM=False):
    dataloader = dataset.getLoader(64)

    model.eval()
    if GPU:
        model.cuda()

    correctCount = 0

    if returnCM:
        class_list = sorted(dataset.getLabels())
        label_to_idx = {c: i for i, c in enumerate(class_list)}
        matrix = torch.zeros(len(class_list), len(class_list), dtype=torch.long)

    for (feature, label) in dataloader:
        if GPU:
            (feature, label) = (feature.cuda(), label.cuda())
        modelOutputs = model(feature)
        (_, outputType) = torch.max(modelOutputs, 1)

        correctCount += torch.eq(outputType, label).sum().item()
        if returnCM:
            pred_for_cm = torch.tensor(
                [label_to_idx[int(p.item())] for p in outputType.detach().cpu()],
                dtype=torch.long
            )

            label_for_cm = torch.tensor(
                [label_to_idx[int(t.item())] for t in label.detach().cpu()],
                dtype=torch.long
            )

            matrix = CM.updateMatrix(pred_for_cm, label_for_cm, matrix)
    testAcc = correctCount / len(dataset)

    if returnCM:
        return 100 * testAcc, matrix
    else:
        return 100 * testAcc


def stageTest_NMC(dataset: Dataset.Dataset1D, model: torch.nn.Module, exemplars: List[Tuple[torch.Tensor, int]], returnCM=False):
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

    if returnCM:
        num_classes = len(class_list)
        matrix = torch.zeros(num_classes, num_classes, dtype=torch.long)
        label_to_idx = {c: i for i, c in enumerate(class_list)}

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

        if returnCM:
            pred_for_cm = torch.tensor(
                [label_to_idx[int(p.item())] for p in pred_labels],
                dtype=torch.long
            )

            label_for_cm = torch.tensor(
                [label_to_idx[int(t.item())] for t in label.detach().cpu()],
                dtype=torch.long
            )

            matrix = CM.updateMatrix(pred_for_cm, label_for_cm, matrix)

    if returnCM:
        return 100 * correctCount / len(dataset), matrix
    else:
        return 100 * correctCount / len(dataset)


def executeStageTSNEByModel(model, dataset, stageLabels, fileName=None, title=None,
                            showLegend=True, saveArray=True, batchSize=64):
    """
    Plot t-SNE image by extracting latent features from model on test dataset.

    Different stages use different colors, while different classes within the
    same stage use different markers.

    :param model: trained model, which should have method model.latent(x).
    :param dataset: test dataset, should support getLoader(batchSize).
    :param stageLabels: stage-label mapping. It can be:
                        1) list/tuple, e.g. [[0,1,2,3,4], [5,6], [7,8], [9,10]]
                        2) dict, e.g. {1:[0,1,2,3,4], 2:[5,6], 3:[7,8], 4:[9,10]}
    :param fileName: name of the saved image. Default None for datetime.
    :param title: title of the generated image, default None for no title.
    :param showLegend: whether to show legend.
    :param saveArray: whether to save t-SNE matrix and labels as npz file.
    :param batchSize: batch size for test dataloader.
    :return: None
    """
    warnings.filterwarnings("ignore", category=FutureWarning)

    model.eval()
    if GPU:
        model.cuda()

    featuresList = []
    labelsList = []

    dataloader = dataset.getLoader(batchSize)

    with torch.no_grad():
        for feature, label in dataloader:
            if GPU:
                feature = feature.cuda()

            latent = model.latent(feature)
            featuresList.append(latent.detach().cpu())
            labelsList.append(label.detach().cpu())

    features = torch.cat(featuresList, dim=0).numpy()
    labels = torch.cat(labelsList, dim=0).numpy()

    class_num = len(numpy.unique(labels))
    print('Total class types: ' + str(class_num))

    tsne = TSNE(n_components=2, init='pca', random_state=0)
    tsneFeatures = tsne.fit_transform(features)

    plotStageMatrixPoint2D(
        tsneFeatures,
        labels,
        stageLabels,
        saveArray=saveArray,
        fileName=fileName,
        title=title,
        showLegend=showLegend,
    )


def plotStageMatrixPoint2D(Mat, labels, stageLabels, saveArray=True,
                           fileName=None, title=None, showLegend=True):
    """
    Plot 2D matrix points. Different stages use different colors,
    while different classes within the same stage use different markers.

    :param Mat: a 2D array with shape (N, 2).
    :param labels: list or 1D array of N labels.
    :param stageLabels: stage-label mapping. It can be:
                        1) list/tuple, e.g. [[0,1,2,3,4], [5,6], [7,8], [9,10]]
                        2) dict, e.g. {1:[0,1,2,3,4], 2:[5,6], 3:[7,8], 4:[9,10]}
    :param saveArray: whether to save 2D matrix and labels as npz file.
    :param fileName: name of the saved image. Default None for datetime.
    :param title: title of the generated image, default None for no title.
    :param showLegend: whether to show legend.
    :return: None
    """
    plt.rcParams['font.sans-serif'] = ['Times New Roman']
    plt.rcParams['axes.titlesize'] = 40
    plt.rcParams['xtick.major.width'] = 2
    plt.rcParams['ytick.major.width'] = 2
    plt.rcParams['xtick.labelsize'] = 30
    plt.rcParams['ytick.labelsize'] = 30
    plt.rcParams['xtick.major.pad'] = 10
    plt.rcParams['ytick.major.pad'] = 10
    plt.rcParams['axes.linewidth'] = 2

    labels = numpy.asarray(labels)

    if isinstance(stageLabels, dict):
        stageItems = list(stageLabels.items())
    else:
        stageItems = [(i + 1, stageLabelList) for i, stageLabelList in enumerate(stageLabels)]

    stageColorMap = {}
    classMarkerMap = {}
    labelStageMap = {}

    colors = [
        '#1f77b4',
        '#ff7f0e',
        '#2ca02c',
        '#d62728',
        '#9467bd',
        '#8c564b',
        '#e377c2',
        '#7f7f7f',
    ]

    markers = [
        '+',
        'x',
        'o',
        '^',
        's',
        'D',
        'v',
        '*',
        'p',
        'h',
    ]

    for stageIndex, (stageName, labelList) in enumerate(stageItems):
        for labelIndex, label in enumerate(labelList):
            stageColorMap[label] = colors[stageIndex % len(colors)]
            classMarkerMap[label] = markers[labelIndex % len(markers)]
            labelStageMap[label] = stageName

    plt.figure(figsize=(10, 8))

    uniqueLabels = numpy.unique(labels)
    for label in uniqueLabels:
        index = labels == label

        color = stageColorMap.get(label, '#000000')
        marker = classMarkerMap.get(label, '+')
        stageName = labelStageMap.get(label, 'unknown')

        if label == 0:
            legendLabel = 'stage {} no fault'.format(stageName)
        else:
            legendLabel = 'stage {} fault {}'.format(stageName, label)

        plt.scatter(
            Mat[index, 0],
            Mat[index, 1],
            c=color,
            marker=marker,
            label=legendLabel,
            linewidth=3,
            s=120,
        )

    if title is not None:
        plt.title(title)

    plt.xlim(-80, 80)
    plt.xticks(numpy.arange(-60, 61, 30))
    plt.ylim(-80, 80)
    plt.yticks(numpy.arange(-60, 61, 30))

    if showLegend:
        plt.legend(fontsize=18, loc='upper right', framealpha=0.5)

    path = './tsne/'
    if not os.path.exists(path):
        os.makedirs(path)

    if fileName is None:
        fileName = datetime.now().strftime("%H%M%S")

    plt.savefig(path + fileName + '.png', bbox_inches='tight')
    plt.close()

    if saveArray:
        numpy.savez(path + fileName + '.npz', mat=Mat, labels=labels)
