import os
import matplotlib.pyplot as plt
import pandas
import numpy

from typing import List, Union


def render(xTicks: List[str], yLabels: List[str], yData: List[List[float]], yColors: List[str],
           yErrors: Union[List[List[float]], None] = None, tableErr: bool = False):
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
        dataFrame.plot.bar(figsize=(20, 12), color=yColors, edgecolor='k', width=0.75, linestyle="-", linewidth=2)
    else:
        dataFrame.plot.bar(figsize=(20, 12), color=yColors, edgecolor='k', width=0.75, linestyle="-", linewidth=2,
                           yerr=yErrors, error_kw=dict(lw=2, capsize=5, capthick=2))

    # Disable the x labels and ticks of chart, using table instead.
    plt.xlabel('')
    plt.xticks([])
    plt.ylim([40, 100])
    plt.yticks(numpy.arange(40, 101, 10))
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
        cell.set_text_props(ha='center', va='center', fontsize=40)

    plt.tight_layout()
    # Adjust the height proportion of chart.
    # This is actually to adjust the proportion of blank space below the whole picture.
    # The table is drawn on this blank space.
    plt.subplots_adjust(bottom=0.51)
    # plt.show()
    if not os.path.exists('./render'):
        os.makedirs('./render')
    plt.savefig('./render/bar_and_table.png')


if __name__ == '__main__':
    import SampleColors

    # Replace your data here
    names = ['10', '20', '30', '40']
    types = ['A', 'B', 'C', 'D', 'E', 'F', 'Ours']
    data = [[71.030, 83.795, 86.520, 89.715],
            [73.685, 85.655, 88.515, 92.205],
            [70.465, 79.160, 83.850, 91.905],
            [75.560, 84.840, 93.305, 96.725],
            [90.220, 96.725, 97.595, 97.825],
            [93.912, 97.037, 98.222, 98.588],
            [95.265, 99.160, 99.170, 99.460]]

    err = [[2.838, 2.285, 2.226, 2.852],
           [4.157, 3.227, 2.953, 3.386],
           [4.361, 6.684, 6.917, 3.296],
           [4.523, 4.656, 4.719, 3.275],
           [0.259, 0.234, 0.223, 0.320],
           [2.574, 1.444, 1.060, 0.803],
           [0.971, 0.490, 0.393, 0.262]]
    colors = SampleColors.akun_6_4b3r

    render(names, types, data, colors, err, True)
