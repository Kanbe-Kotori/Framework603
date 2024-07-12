import os
import matplotlib.pyplot as plt
import numpy
from numpy import ndarray
from GenericDataStructures import RawSensorData

from typing import Union, List


def singleSensor(singleData: Union[RawSensorData, ndarray], filePath: str, fileName: str, color=None, tick=True,
                 tickDivisor: float = 1, tickRange: float = 100):
    """
    Visualize the given single sensor data as a 2D waveform image,
    and then save the result into specified path with specified name.

    :param singleData: ONE single sensor data, maybe cut by MovingWindow.py in module 2.
    :param filePath: output path of generated image
    :param fileName: file name of generated image
    :param color: color of the generated wave img. None for default color.
    :param tick: whether the axis of the generated image contain ticks. Default True.
    :param tickDivisor: value on tick will be divided by this, can be sampling frequency to see actual time. Default 1.
    :param tickRange: The value of a small grid on a tick. Default 100.
    :return: nil
    """
    if isinstance(singleData, RawSensorData):
        assert not singleData.multiChannel()
        singleData = singleData.data
    assert singleData.ndim <= 2
    if singleData.ndim == 2:
        assert singleData.shape[0] == 1
        singleData = singleData.squeeze()

    plt.rcParams['font.sans-serif'] = ['Times New Roman']
    plt.rcParams['xtick.major.width'] = 1
    plt.rcParams['ytick.major.width'] = 1
    plt.rcParams['xtick.labelsize'] = 16
    plt.rcParams['ytick.labelsize'] = 16
    plt.rcParams['axes.linewidth'] = 1
    plt.figure(figsize=(15, 6))
    if not tick:
        plt.xticks([])
        plt.yticks([])
    else:
        plt.xticks(numpy.arange(0, len(singleData) / tickDivisor, tickRange))
        # plt.ylim(-1, 1)
        # plt.yticks(numpy.arange(-1, 1.01, 0.25))
    x = numpy.arange(len(singleData)) / tickDivisor
    if color is None:
        plt.plot(x, singleData)
    else:
        plt.plot(x, singleData, color=color)

    if not os.path.isdir(filePath):
        os.makedirs(filePath)
    fullName = os.path.join(filePath, fileName)
    plt.savefig(fullName)
    plt.close()


def multiSensor(multiData: Union[RawSensorData, ndarray], filePath: str, fileName: str, colorList: List = None,
                sensorNames=None, tick=True, tickDivisor: float = 1, tickRange: float = 100):
    """
    Visualize the given single sensor data as a 2D waveform image,
    and then save the result into specified path with specified name.

    :param multiData: ONE multi sensor data, maybe cut by MovingWindow.py in module 2.
    :param filePath: output path of generated image
    :param fileName: file name of generated image
    :param colorList: color list of every channel. None for default color.
    :param sensorNames: sensor names.
    :param tick: whether the axis of the generated image contain ticks. Default True.
    :param tickDivisor: value on tick will be divided by this, can be sampling frequency to see actual time. Default 1.
    :param tickRange: The value of a small grid on a tick. Default 100.
    :return: nil
    """
    if isinstance(multiData, RawSensorData):
        assert multiData.multiChannel()
        multiData = multiData.data
    assert multiData.ndim == 2
    numChannel = multiData.shape[0]
    assert numChannel > 1

    plt.rcParams['font.sans-serif'] = ['Times New Roman']
    plt.rcParams['xtick.major.width'] = 1
    plt.rcParams['ytick.major.width'] = 1
    plt.rcParams['xtick.labelsize'] = 16
    plt.rcParams['ytick.labelsize'] = 16
    plt.rcParams['axes.linewidth'] = 1
    plt.figure(figsize=(15, 6))
    if not tick:
        plt.xticks([])
        plt.yticks([])
    else:
        plt.xticks(numpy.arange(0, multiData.shape[1] / tickDivisor, tickRange))
        # plt.ylim(-1, 1)
        # plt.yticks(numpy.arange(-1, 1.01, 0.25))
    if colorList is None:
        colorList = plt.cm.jet(numpy.linspace(0, 1, numChannel))
    if sensorNames is None:
        sensorNames = ['Sensor {}'.format(i) for i in range(numChannel)]

    x = numpy.arange(multiData.shape[1]) / tickDivisor
    for i in range(numChannel):
        plt.plot(x, multiData[i], color=colorList[i], label=sensorNames[i])

    plt.legend(fontsize=12, loc='upper right')

    if not os.path.isdir(filePath):
        os.makedirs(filePath)
    fullName = os.path.join(filePath, fileName)
    plt.savefig(fullName)
    plt.close()


def multiSensor3D(multiData: Union[RawSensorData, ndarray], filePath: str, fileName: str, colorList: List = None,
                sensorNames=None, tickDivisor: float = 1):
    if isinstance(multiData, RawSensorData):
        assert multiData.multiChannel()
        multiData = multiData.data
    assert multiData.ndim == 2
    numChannel = multiData.shape[0]
    assert numChannel > 1

    plt.rcParams['font.sans-serif'] = ['Times New Roman']

    fig = plt.figure(figsize=(10, 6))
    ax = fig.add_axes([0, 0, 1, 1], projection='3d')
    ax.tick_params(axis='both', which='major', labelsize=20, width=2, pad=10)

    x = numpy.arange(multiData.shape[1]) / tickDivisor
    for i in range(numChannel)[::-1]:
        ax.plot(x, multiData[i], zs=i, zdir='y', color=colorList[i], label=sensorNames[i])

    ax.set_xlabel('Time', fontsize=20, labelpad=20)
    ax.set_ylabel('Channel', fontsize=20, labelpad=10)
    ax.set_zlabel('Value', fontsize=20, labelpad=20)

    ax.set_yticks([0, 1, 2])
    ax.set_yticklabels([])
    ax.set_zlim(-1, 1)
    ax.set_zticks(numpy.arange(-1, 1.1, 0.5))
    # ax.legend(fontsize=20)
    handles, labels = ax.get_legend_handles_labels()
    handles = handles[::-1]
    labels = labels[::-1]
    ax.legend(handles, labels, fontsize=20, loc='upper right')

    ax.set_box_aspect([4.5, 3, 1.5])

    # The first value adjusts up and down, and the second adjusts left and right
    ax.view_init(elev=25, azim=-115)

    if not os.path.isdir(filePath):
        os.makedirs(filePath)
    fullName = os.path.join(filePath, fileName)
    plt.savefig(fullName)
    plt.close()
