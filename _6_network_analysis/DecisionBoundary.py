import os.path
import numpy
import matplotlib.pyplot as plt
import matplotlib.tri as tri
import warnings
from sklearn.manifold import TSNE

map_color = {10: 'k', 0: 'gray',
             1: 'r', 2: 'orange', 3: 'yellow', 4: 'lime', 5: 'g', 6: 'cyan', 7: 'b', 8: 'blueviolet', 9: 'pink'}


def TSNEAndExecute(features, labels, preds, fileName=None, title=None):
    """
    Plot decision boundary image with given data, label and prediction result.
    The features will be descended to 2-dimension by TSNE before plot.

    :param features: a 2D array with the shape of (N, M), representing N samples with M features each.
    :param labels: list of N labels.
    :param preds: list of N prediction results.
    :param fileName: name of the saved image. Default None for datetime.
    :param title: title of the generated img, default None for no title.
    :return: nil
    """
    warnings.filterwarnings("ignore", category=FutureWarning)
    tsne = TSNE(n_components=2, init='pca', random_state=0)
    TSNEFeatures = tsne.fit_transform(features)
    execute(TSNEFeatures, labels, preds, fileName=fileName, title=title)


def execute(Mat, labels, preds, saveArray=False, fileName=None, title=None):
    plt.rcParams['font.sans-serif'] = ['Times New Roman']
    plt.rcParams['axes.titlesize'] = 40
    plt.rcParams['xtick.major.width'] = 2
    plt.rcParams['ytick.major.width'] = 2
    plt.rcParams['xtick.labelsize'] = 30
    plt.rcParams['ytick.labelsize'] = 30
    plt.rcParams['xtick.major.pad'] = 10
    plt.rcParams['ytick.major.pad'] = 10
    plt.rcParams['axes.linewidth'] = 2

    x = Mat[:, 0]
    y = Mat[:, 1]
    T = tri.Triangulation(x, y)
    z = preds.flatten()
    uniqueLabels = numpy.unique(labels)
    labeledX = {key: [] for key in uniqueLabels}
    labeledY = {key: [] for key in uniqueLabels}
    for x1, y1, label1 in zip(x, y, labels):
        labeledX[label1].append(x1)
        labeledY[label1].append(y1)

    plt.figure(figsize=(10, 8))
    levels = numpy.linspace(0.2, 0.8, 7)
    contour = plt.tricontourf(T, z, cmap='Blues', levels=levels, alpha=0.5)
    plt.colorbar(contour)

    for intLabel in uniqueLabels:
        if intLabel == 0:
            legendLabel = 'no fault'
        else:
            legendLabel = 'fault ' + str(intLabel)
        plt.scatter(labeledX[intLabel], labeledY[intLabel], c=map_color[intLabel], marker='+', label=legendLabel, linewidth=2, s=80)

    if title is not None:
        plt.title(title)
    plt.xlim(-80, 80)
    plt.xticks(numpy.arange(-60, 61, 30))
    plt.ylim(-80, 80)
    plt.yticks(numpy.arange(-60, 61, 30))
    # plt.legend(fontsize=20, loc='upper right', framealpha=0.5)

    # plt.show()
    path = './db/'
    if not os.path.exists(path):
        os.makedirs(path)

    if fileName is None:
        from datetime import datetime
        fileName = datetime.now().strftime("%H%M%S")
    plt.savefig(path + fileName + '.png')
    plt.close()

    if saveArray:
        numpy.savez(path + fileName + '.npz', mat=Mat, labels=labels, preds=preds)


if __name__ == '__main__':
    path = './input'
    allFiles = os.listdir(path)
    npzFiles = [f for f in allFiles if f.endswith('.npz')]

    for file in npzFiles:
        file_path = os.path.join(path, file)
        arrayData = numpy.load(file_path)
        TSNEAndExecute(arrayData['mat'], arrayData['labels'], arrayData['preds'], file[0], None)
