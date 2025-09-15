import os.path
import warnings
import numpy
import matplotlib.pyplot as plt
import matplotlib.colors as colors
from sklearn.manifold import TSNE


map_color = {0: 'gray', 1: 'r', 2: 'orange', 3: 'yellow', 4: 'lime', 5: 'b'}

# map_color = {}
# for i in range(9):
#     normalized_value = i / 9.0
#     cmap = plt.get_cmap('rainbow')
#     color = colors.to_hex(cmap(normalized_value))
#     map_color[i] = color


def execute(features, labels, fileName=None, title=None):
    """
    Plot TSNE image with given data and label.

    :param features: a 2D array with the shape of (N, M), representing N samples with M features each.
    :param labels: list of N labels.
    :param fileName: name of the saved image. Default None for datetime.
    :param title: title of the generated img, default None for no title.
    :return: nil
    """
    warnings.filterwarnings("ignore", category=FutureWarning)
    tsne = TSNE(n_components=2, init='pca', random_state=0)
    # The number of types of labels to be classified.
    class_num = len(numpy.unique(labels))
    print('Total class types: ' + str(class_num))

    # Reduce the high-dimensional features to 2 dimensions using PCA.
    TSNEFeatures = tsne.fit_transform(features)
    plotMatrixPoint2D(TSNEFeatures, labels, fileName=fileName, title=title)


def plotMatrixPoint2D(Mat, labels, saveArray=True, fileName=None, title=None):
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
    uniqueLabels = numpy.unique(labels)
    labeledX = {key: [] for key in uniqueLabels}
    labeledY = {key: [] for key in uniqueLabels}
    for x1, y1, label1 in zip(x, y, labels):
        labeledX[label1].append(x1)
        labeledY[label1].append(y1)

    plt.figure(figsize=(10, 8))
    for intLabel in uniqueLabels:
        if intLabel == 0:
            legendLabel = 'no fault'
        else:
            legendLabel = 'fault ' + str(intLabel)
        plt.scatter(labeledX[intLabel], labeledY[intLabel], c=map_color[intLabel], marker='+', label=legendLabel, linewidth=3, s=120)

    if title is not None:
        plt.title(title)
    plt.xlim(-80, 80)
    plt.xticks(numpy.arange(-60, 61, 30))
    plt.ylim(-80, 80)
    plt.yticks(numpy.arange(-60, 61, 30))
    # plt.legend(fontsize=30, loc='upper right', framealpha=0.5)

    # plt.show()
    path = './tsne/'
    if not os.path.exists(path):
        os.makedirs(path)

    if fileName is None:
        from datetime import datetime
        fileName = datetime.now().strftime("%H%M%S")
    plt.savefig(path + fileName + '.png')
    plt.close()

    if saveArray:
        numpy.savez(path + fileName + '.npz', mat=Mat, labels=labels)


def plotMatrixPoint3D(Mat, labels):
    # TODO rcParams
    x = Mat[:, 0]
    y = Mat[:, 1]
    z = Mat[:, 2]
    uniqueLabels = numpy.unique(labels)
    labeledX = {key: [] for key in uniqueLabels}
    labeledY = {key: [] for key in uniqueLabels}
    labeledZ = {key: [] for key in uniqueLabels}
    for x1, y1, z1, label1 in zip(x, y, z, labels):
        labeledX[label1 - 1].append(x1)
        labeledY[label1 - 1].append(y1)
        labeledZ[label1 - 1].append(z1)

    fig = plt.figure(figsize=(10, 8))
    ax = fig.add_subplot(111, projection='3d')
    for intLabel in uniqueLabels:
        if intLabel == 0:
            legendLabel = 'no fault'
        else:
            legendLabel = 'fault ' + str(intLabel)
        ax.scatter(labeledX[intLabel], labeledY[intLabel], labeledZ[intLabel], c=map_color[intLabel],
                   marker='+', label=legendLabel)

    plt.legend()
    plt.show()


def executeFromNpz(path: str):
    arrayData = numpy.load(path)
    plotMatrixPoint2D(arrayData['mat'], arrayData['labels'], False)


def plotLegendOnly(title=None, fileName=None):
    plt.rcParams['font.sans-serif'] = ['Times New Roman']
    plt.rcParams['axes.titlesize'] = 40
    plt.rcParams['xtick.major.width'] = 2
    plt.rcParams['ytick.major.width'] = 2
    plt.rcParams['xtick.labelsize'] = 30
    plt.rcParams['ytick.labelsize'] = 30
    plt.rcParams['xtick.major.pad'] = 10
    plt.rcParams['ytick.major.pad'] = 10
    plt.rcParams['axes.linewidth'] = 2

    plt.figure(figsize=(10, 8))

    handles = []
    labels = []
    for intLabel in map_color.keys():
        if intLabel == 0:
            legendLabel = 'no fault'
        else:
            legendLabel = 'fault ' + str(intLabel)
        handle = plt.scatter([], [], c=map_color[intLabel], marker='+', linewidth=3, s=120)
        handles.append(handle)
        labels.append(legendLabel)

    if title is not None:
        plt.title(title)

    plt.legend(handles, labels, fontsize=30, loc='upper center', bbox_to_anchor=(0.5, -0.1), ncol=3, framealpha=0.5)

    plt.axis('off')

    path = './tsne/'
    if not os.path.exists(path):
        os.makedirs(path)

    if fileName is None:
        from datetime import datetime
        fileName = datetime.now().strftime("legend_%H%M%S")

    plt.savefig(path + fileName + '_legend.png', bbox_inches='tight')
    plt.close()


if __name__ == '__main__':
    plotLegendOnly()
    # path = './input'
    # all_files = os.listdir(path)
    # npz_files = [f for f in all_files if f.endswith('.npz')]
    #
    # for npz_file in npz_files:
    #     file_path = os.path.join(path, npz_file)
    #     arrayData = numpy.load(file_path)
    #     plotMatrixPoint2D(arrayData['mat'], arrayData['labels'], False, fileName=npz_file.replace('.npz', ''))
