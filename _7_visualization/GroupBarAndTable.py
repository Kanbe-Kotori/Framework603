import os
import matplotlib.pyplot as plt
import pandas
import numpy

from typing import List, Optional


def render(xTicks: List[str], yLabels: List[str], yData: List[List[float]], yColors: List[str],
           yErrors: Optional[List[List[float]]] = None, tableErr: bool = False):
    """
    Generate a grouped bar chart and a table below it (as x ticks), based on the input data and color.
    To avoid having too many method parameters, some parameters have been hardcoded in the method.
    Please modify them manually when using.

    :param xTicks: list of ticks for the data on the x-axis.
    :param yLabels: list of data names that appear in the legend.
    :param yData: 2D list of data with shape (xTicks, yLabels).
    :param yColors: list of colors for the bars, which also appear in the legend.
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

    # Adjust the total height to control the chart height
    plt.figure(figsize=(20, 12))

    dataFrame = pandas.DataFrame(data=yData, columns=xTicks, index=yLabels)
    # A very confusing implementation of transposition, or to exchange rows and columns
    dataFrame = dataFrame.stack().unstack(0)

    # Different from GroupBar.py, implementation of grouped bar chart based on Pandas
    if yErrors is None:
        dataFrame.plot.bar(figsize=(20, 12), color=yColors, edgecolor='k', width=0.4, linestyle="-", linewidth=2)
    else:
        dataFrame.plot.bar(figsize=(20, 12), color=yColors, edgecolor='k', width=0.75, linestyle="-", linewidth=2,
                           yerr=yErrors, error_kw=dict(lw=2, capsize=5, capthick=2))

    # Disable the x labels and ticks of chart, using table instead.
    plt.xlabel('')
    plt.xticks([])
    plt.ylim([70, 100])
    plt.yticks(numpy.arange(70, 101, 5))
    plt.ylabel('Accuracy (%)', fontsize=50)
    plt.legend(fontsize=30, loc='upper left', framealpha=0.3)
    # plt.gca().yaxis.set_label_position('right')
    # plt.gca().yaxis.tick_right()
    # plt.ylabel('Accuracy (%)', fontsize=40)
    # plt.legend(fontsize=30, bbox_to_anchor=(-0.32, 0.9), loc='upper left', framealpha=0.5)

    if not tableErr:
        strData = [[f"{num:.2f}" for num in line] for line in yData]
    else:
        assert yErrors is not None
        strData = [['{:.2f}({:.2f})'.format(yData[i][j], yErrors[i][j]) for j in range(len(yData[0]))]
                   for i in range(len(yData))]
    table = plt.table(cellText=strData, rowLabels=yLabels, colLabels=xTicks, loc='bottom')
    # Adjust height of table by scale.
    table.scale(1, 7.5)
    table.auto_set_font_size(False)
    for key, cell in table.get_celld().items():
        cell.set_linewidth(2)
        cell.set_text_props(ha='center', va='center', fontsize=35)

    plt.tight_layout()
    # Adjust the height proportion of chart.
    # This is actually to adjust the proportion of blank space below the whole picture.
    # The table is drawn on this blank space.
    plt.subplots_adjust(bottom=0.46)
    # plt.show()
    if not os.path.exists('./render'):
        os.makedirs('./render')
    plt.savefig('./render/bar_and_table.png')


if __name__ == '__main__':
    import SampleColors

    # Replace your data here
    names = ['CWCNN', 'FCSTGNN', 'PatchTST', 'TimesNet', 'LiconvFormer', 'Proposed']
    types = ['Average', 'Max', 'Min']
    data = [
        [87.53, 85.26, 85.99, 87.03, 90.17, 96.24],
        [90.09, 87.24, 86.97, 87.60, 91.19, 96.64],
        [83.37, 83.69, 84.20, 86.18, 89.45, 95.50],
    ]

    colors = [SampleColors.genshin_inazuma8[i] for i in [2, 4, 3]]

    render(names, types, data, colors, None)
