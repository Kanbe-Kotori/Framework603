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
    contour = plt.tricontourf(T, z, cmap='binary', alpha=0.5)
    plt.colorbar(contour, label='pred')

    for intLabel in uniqueLabels:
        if intLabel == 0:
            legendLabel = 'no fault'
        else:
            legendLabel = 'fault ' + str(intLabel)
        plt.scatter(labeledX[intLabel], labeledY[intLabel], c=map_color[intLabel], marker='+', label=legendLabel)

    if title is not None:
        plt.title(title)
    plt.xlim(-100, 140)
    plt.xticks(numpy.arange(-80, 121, 40))
    plt.ylim(-100, 100)
    plt.yticks(numpy.arange(-80, 81, 40))
    plt.legend(fontsize=20, loc='upper right', framealpha=0.5)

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
