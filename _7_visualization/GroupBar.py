import os
import numpy
import matplotlib.pyplot as plt

from typing import List, Union


def render(xTicks: List[str], yLabels: List[str], yData: List[List[float]], yColors: List[str],
           yErrors: Union[List[List[float]], None] = None):
    """
    Generate a grouped bar chart based on the input data and color.
    To avoid having too many method parameters, some parameters have been hardcoded in the method.
    Please modify them manually when using.

    :param xTicks: list of ticks for the data on the x-axis.
    :param yLabels: list of data names that appear in the legend.
    :param yData: 2D list of data with shape (xTicks, yLabels).
    :param yColors: list of colors for the bars, which also appear in the legend.
    :param yErrors: standard deviation (or anything else) of y. None for not render.
    :return: nil
    """
    plt.rcParams['font.sans-serif'] = ['Times New Roman']
    plt.rcParams['xtick.major.width'] = 2
    plt.rcParams['ytick.major.width'] = 2
    plt.rcParams['xtick.labelsize'] = 30
    plt.rcParams['ytick.labelsize'] = 30
    plt.rcParams['xtick.major.pad'] = 10
    plt.rcParams['ytick.major.pad'] = 10
    plt.rcParams['axes.linewidth'] = 2

    plt.figure(figsize=(20, 10))

    xCount = len(xTicks)
    yCount = len(yLabels)

    xLoc = numpy.arange(xCount)
    barWidth = 0.15
    edgeWidth = 2
    edgeColor = 'k'
    for i in range(yCount):
        if yErrors is None:
            plt.bar(xLoc + barWidth * (i - (yCount - 1) / 2), yData[i], barWidth,
                    label=yLabels[i], color=yColors[i], edgecolor=edgeColor, linewidth=edgeWidth)
        else:
            plt.bar(xLoc + barWidth * (i - (yCount - 1) / 2), yData[i], barWidth,
                    label=yLabels[i], color=yColors[i], edgecolor=edgeColor, linewidth=edgeWidth,
                    yerr=yErrors[i], error_kw=dict(lw=2, capsize=5, capthick=2))

    plt.title('Title', fontsize=40)
    plt.xlabel('X Label', fontsize=30)
    plt.xticks(xLoc, xTicks)
    plt.ylim([40, 100])
    plt.yticks(numpy.arange(40, 101, 10))
    plt.ylabel('Accuracy (%)', fontsize=30)

    plt.legend(fontsize=30)
    # plt.show()
    if not os.path.exists('./render'):
        os.makedirs('./render')
    plt.savefig('./render/bar.png')


def renderTable(xHeaders: List[str], yHeaders: List[str], yData: List[List[float]],
                yErrors: Union[List[List[float]], None] = None):
    """
    Generate the table corresponding to the grouped bar chart.
    It is more recommended to use GroupBarAndTable.py if the table is not used alone.

    :param xHeaders: list of the header of the x-axis.
    :param yHeaders: list of the header of the y-axis.
    :param yData: 2D list of data with shape (xHeaders, yHeaders).
    :param yErrors: standard deviation (or anything else) of y. None for not render.
    :return: nil
    """
    if yErrors is None:
        strData = [[f"{num:.2f}" for num in line] for line in yData]
    else:
        strData = [['{:.2f}({:.2f})'.format(yData[i][j], yErrors[i][j]) for j in range(len(yData[0]))]
                   for i in range(len(yData))]

    fig, ax = plt.subplots(figsize=(20, 5))
    ax.axis('off')
    table = ax.table(cellText=strData, rowLabels=yHeaders, colLabels=xHeaders, loc='center')

    # Change the font size and line weight of the table.
    for key, cell in table.get_celld().items():
        cell.set_linewidth(2)
        cell.set_height(0.15)
        cell.set_text_props(fontname='Times New Roman', fontsize=20, ha='center', va='center')

    # plt.show()
    if not os.path.exists('./render'):
        os.makedirs('./render')
    plt.savefig('./render/table.png')


if __name__ == '__main__':
    import SampleColors

    # Replace your data here
    names = ['1:100', '1:50', '1:25', '1:20', '1:10', '1:5', '1:2', '1:1']
    types = ['Function A', 'Function B', 'Function C', 'Function D', 'Ours']
    data = [[58.72, 63.61, 78.07, 78.15, 85.70, 89.18, 92.65, 94.81],
            [58.01, 61.42, 70.79, 71.40, 76.13, 82.41, 85.22, 87.30],
            [59.05, 62.04, 71.90, 72.72, 75.27, 76.87, 78.34, 79.06],
            [58.57, 68.88, 76.82, 78.08, 81.46, 88.94, 94.16, 95.02],
            [58.23, 70.85, 81.58, 83.23, 88.97, 93.61, 96.90, 97.00]]
    err = [[1] * 8 for _ in range(5)]
    colors = SampleColors.akun_6_4b1r

    render(names, types, data, colors, err)
    renderTable(names, types, data, err)
