import os
import numpy
import matplotlib.pyplot as plt

from typing import List, Union


def render(xTicks: List[str], yLabels: List[str], yData: List[List[float]], yColors: List[str], yMarkers: List[str],
           yErrors: Union[List[List[float]], None] = None, tableErr: bool = False):
    """
    Generate a line chart and a table below it (as x ticks), based on the input data and color.
    To avoid having too many method parameters, some parameters have been hardcoded in the method.
    Please modify them manually when using.

    :param xTicks: list of ticks for the data on the x-axis.
    :param yLabels: list of data names that appear in the legend.
    :param yData: 2D list of data with shape (xTicks, yLabels).
    :param yColors: list of colors for the bars, which also appear in the legend.
    :param yMarkers: list of markers for the bars, which also appear in the legend.
    :param yErrors: standard deviation (or anything else) of y. None for not render.
    :param tableErr: whether render yErrors in table.
    :return: nil
    """
    plt.rcParams['font.sans-serif'] = ['Times New Roman']
    plt.rcParams['xtick.major.width'] = 2
    plt.rcParams['ytick.major.width'] = 2
    plt.rcParams['xtick.labelsize'] = 40
    plt.rcParams['ytick.labelsize'] = 40
    plt.rcParams['xtick.major.pad'] = 10
    plt.rcParams['ytick.major.pad'] = 10
    plt.rcParams['axes.linewidth'] = 2
    plt.figure(figsize=(20, 12))

    xCount = len(xTicks)
    yCount = len(yLabels)

    for i in range(yCount):
        if yErrors is None:
            plt.plot(xTicks, yData[i], yMarkers[i], color=yColors[i], label=yLabels[i], linewidth=5, markersize=20)
        else:
            plt.errorbar(xTicks, yData[i], yerr=yErrors[i], fmt=yMarkers[i], color=yColors[i], label=yLabels[i],
                         linewidth=2, markersize=10, capsize=5, capthick=2)
    # Disable the x labels and ticks of chart, using table instead.
    plt.xlabel('')
    plt.xticks([])
    plt.ylim([0, 4])
    plt.yticks(numpy.arange(0, 4, 0.5))
    plt.ylabel('Y Label', fontsize=50)
    plt.legend(fontsize=30, loc='upper left')

    strData = [[f"{num:.3f}" if num is not None else '-' for num in line] for line in yData]
    table = plt.table(cellText=strData, rowLabels=yLabels, colLabels=xTicks, loc='bottom')
    # Adjust height of table by scale.
    table.scale(1, 7.5)
    for key, cell in table.get_celld().items():
        cell.set_linewidth(2)
        cell.set_text_props(ha='center', va='center', fontsize=40)

    plt.tight_layout()
    # Adjust the height proportion of chart.
    # This is actually to adjust the proportion of blank space below the whole picture.
    # The table is drawn on this blank space.
    plt.subplots_adjust(bottom=0.46)

    # plt.show()
    if not os.path.exists('./render'):
        os.makedirs('./render')
    plt.savefig('./render/line_and_table.png')


if __name__ == '__main__':
    import SampleColors

    # Replace your data here
    names = ['fault' + str(i) for i in range(1, 10)]
    types = ['Function A', 'Function B', 'Function C', 'Function D', 'Ours']
    data = [[1.583, 1.683, 1.716, 1.359, 1.754, 2.012, 2.226, 1.680, 1.859],
            [1.131, 1.179, 1.338, 1.124, 1.361, 1.427, 1.494, 1.507, 1.556],
            [2.413, 2.702, 2.604, 2.252, 3.086, 2.835, 3.106, 2.544, 3.523],
            [1.355, 1.442, 1.584, 1.354, 1.804, 2.017, 1.979, 1.582, 1.946],
            [0.758, 0.809, 0.855, 0.809, 0.964, 0.962, 1.171, 1.106, 1.093]]
    err = [[0.3] * 9 for _ in range(5)]
    colors = SampleColors.akun_13_full
    colors = [colors[0], colors[2], colors[3], colors[4], colors[6]]

    render(names, types, data, colors, ['s-', 'o-', 'v-', 'D-', '*-'], err)
