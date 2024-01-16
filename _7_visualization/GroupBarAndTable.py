import os
import matplotlib.pyplot as plt
import pandas
import numpy

from typing import List


def render(xTicks: List[str], yLabels: List[str], yData: List[List[float]], yColors: List[str]):
    """
    Generate a grouped bar chart and a table below it (as x ticks), based on the input data and color.
    To avoid having too many method parameters, some parameters have been hardcoded in the method.
    Please modify them manually when using.

    :param xTicks: list of ticks for the data on the x-axis.
    :param yLabels: list of data names that appear in the legend.
    :param yData: 2D list of data with shape (xTicks, yLabels).
    :param yColors: list of colors for the bars, which also appear in the legend.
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

    # Adjust the total height to control the chart height
    plt.figure(figsize=(20, 12))

    dataFrame = pandas.DataFrame(data=yData, columns=xTicks, index=yLabels)
    # A very confusing implementation of transposition, or to exchange rows and columns
    dataFrame = dataFrame.stack().unstack(0)

    # Different from GroupBar.py, implementation of grouped bar chart based on Pandas
    ax = dataFrame.plot.bar(figsize=(20, 12), color=yColors, edgecolor='k', width=0.75, linestyle="-", linewidth=2)

    # Disable the x labels and ticks of chart, using table instead.
    plt.xlabel('')
    plt.xticks([])
    plt.ylim([40, 100])
    plt.yticks(numpy.arange(40, 101, 10))
    plt.ylabel('Accuracy (%)', fontsize=50)
    plt.legend(fontsize=30, loc='upper left')

    strData = [[f"{num:.2f}" if num is not None else '-' for num in line] for line in yData]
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
    plt.subplots_adjust(bottom=0.45)
    # plt.show()
    if not os.path.exists('./render'):
        os.makedirs('./render')
    plt.savefig('./render/bar_and_table.png')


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
    colors = SampleColors.akun_6_4b1r

    render(names, types, data, colors)
