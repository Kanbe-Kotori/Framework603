import os

import numpy
from matplotlib import pyplot as plt
from numpy import ndarray
from sklearn.metrics import roc_auc_score, roc_curve

from typing import List, Tuple


colors = ['b', 'r', 'g', 'cyan']


def render(listScore: List[Tuple[ndarray, ndarray]], listName: List[str], savePath=None):
    """
    Render the AUROC Img.

    :param listScore: list of [fpr, tpr] tuples. Each tuple corresponds to a curve.
    :param listName: list of names.
    :param savePath: save path for the rendered image, None for directly display without saving.
    :return: nil
    """
    plt.rcParams['font.sans-serif'] = ['Times New Roman']
    plt.rcParams['axes.titlesize'] = 40
    plt.rcParams['lines.linewidth'] = 3
    plt.rcParams['grid.linewidth'] = 0
    plt.rcParams['xtick.major.width'] = 2
    plt.rcParams['ytick.major.width'] = 2
    plt.rcParams['xtick.labelsize'] = 30
    plt.rcParams['ytick.labelsize'] = 30
    plt.rcParams['xtick.major.pad'] = 10
    plt.rcParams['ytick.major.pad'] = 10
    plt.rcParams['axes.linewidth'] = 2
    plt.rcParams['axes.labelsize'] = 30

    plt.figure(figsize=(10, 9))

    for idx, (realScores, fakeScores) in enumerate(listScore):
        labels = [1] * len(realScores) + [0] * len(fakeScores)
        allScores = numpy.concatenate((realScores, fakeScores), axis=0)

        auc = roc_auc_score(labels, allScores)
        fpr, tpr, thresholds = roc_curve(labels, allScores)
        plt.plot(fpr, tpr, color=colors[idx], label=listName[idx])

    plt.plot([0, 1], [0, 1], color='gray', linestyle='--')
    plt.xlim([0.0, 1.0])
    plt.ylim([0.0, 1.0])
    plt.xlabel('False Positive Rate')
    plt.ylabel('True Positive Rate')
    # plt.title('Receiver Operating Characteristic')
    plt.legend(fontsize=30, loc='lower right', framealpha=1)
    plt.grid()
    if savePath is None:
        plt.show()
    else:
        plt.savefig(savePath)


if __name__ == '__main__':
    path = './input'

    for _ in range(1, 6):
        listData, listName = [], []
        for root, dirs, files in os.walk(path):
            for file in files:
                if file.startswith(str(_)):
                    file_path = os.path.join(root, file)
                    arrayData = numpy.load(file_path)
                    listData.append((arrayData['tpr'], arrayData['fpr']))
                    listName.append(os.path.basename(root))

        render(listData, listName, savePath='./render/{}'.format(_))
