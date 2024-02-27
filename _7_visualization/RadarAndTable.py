import os
import numpy
import matplotlib.pyplot as plt

from typing import List


def render(xLabels: List[str], yLabels: List[str], yData: List[List[float]], yColors: List[str]):
    """
    Generate a radar chart based on the input data and color.
    To avoid having too many method parameters, some parameters have been hardcoded in the method.
    Please modify them manually when using.

    :param xLabels: list of labels for the data on the x-axis.
    :param yLabels: list of data names that appear in the legend.
    :param yData: 2D list of data with shape (xLabels, yLabels).
    :param yColors: list of colors for the bars, which also appear in the legend.
    :return: nil
    """
    plt.rcParams['font.sans-serif'] = ['Times New Roman']
    plt.rcParams['xtick.labelsize'] = 30
    plt.rcParams['ytick.labelsize'] = 30
    plt.rcParams['xtick.major.pad'] = 40
    plt.rcParams['axes.linewidth'] = 2

    plt.figure(figsize=(20, 8))

    plt.subplot(121, projection='polar')

    xCount = len(xLabels)
    yCount = len(yLabels)

    xLabelCircle = xLabels + [xLabels[0]]
    yDataCircle = [line + [line[0]] for line in yData]

    xLoc = numpy.linspace(0, numpy.pi * 2, xCount + 1) + numpy.pi * 1.5
    xLoc = [loc if loc < numpy.pi * 2 else loc - numpy.pi * 2 for loc in xLoc]
    for i in range(yCount):
        plt.polar(xLoc, yDataCircle[i], label=yLabels[i], linewidth=3, color=yColors[i])

    plt.xticks(xLoc, xLabelCircle)
    plt.ylim(50, 100)
    plt.yticks(numpy.arange(50, 101, 10))
    legend = plt.legend(fontsize=24, loc='upper left', bbox_to_anchor=(-0.2, 0.95))
    legend.get_frame().set_alpha(0.5)

    plt.subplot(122)
    plt.axis('off')

    strData = [[f"{num:.2f}" for num in line] for line in yData]
    allData = [[yLabel] + row for yLabel, row in zip(yLabels, strData)]
    allData.insert(0, [''] + xLabels)

    table = plt.table(cellText=allData, loc='center')
    # Adjust height of table by scale.
    table.scale(1.25, 6)
    for key, cell00 in table.get_celld().items():
        _, j = key
        if j == 0:
            cell00.set_width(cell00.get_width() + 0.15)
        cell00.set_linewidth(2)
        cell00.set_text_props(ha='center', va='center', fontsize=30)

    plt.tight_layout()
    plt.subplots_adjust(wspace=0.3, left=0.05, right=0.91)
    # plt.show()
    if not os.path.exists('./render'):
        os.makedirs('./render')
    plt.savefig('./render/radar_and_table.png')


if __name__ == '__main__':
    import SampleColors

    # Replace your data here
    names = ['no noise', '3 dB', '0 dB', '-3 dB', '-6 dB']
    types = ['Function A', 'Function B', 'Function C', 'Function D', 'Ours']
    data = [[71.09, 65.53, 60.88, 55.61, 53.63],
            [93.39, 81.96, 74.74, 66.21, 60.05],
            [94.38, 88.91, 77.96, 62.16, 59.73],
            [94.74, 89.87, 83.95, 76.47, 72.66],
            [98.68, 90.20, 87.74, 79.09, 74.33]]

    colors = SampleColors.akun_6_4b1r

    render(names, types, data, colors)
