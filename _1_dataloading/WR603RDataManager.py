import os
import re

import numpy
from numpy import ndarray
from pathlib import Path
from typing import Union, List, Dict, Tuple

from GenericDataStructures import RawSensorData

# Absolute root path
rootPath: str = os.path.join(Path(__file__).parent.parent, '_0_rawdata', 'WR603Release')

labelDict: Dict[Tuple[int, str], int] = dict()
labelDict[(0, "normal")] = 0
labelDict[(0, "falan")] = 1
labelDict[(0, "falan_2mm")] = 9
labelDict[(0, "gunziguding")] = 2
labelDict[(0, "gunzikasi_rightback")] = 7
labelDict[(0, "gunzimosun")] = 3
labelDict[(0, "gunziqueshi")] = 4
labelDict[(0, "gunziqueshi_rightback")] = 8
labelDict[(0, "tanhuang")] = 10
labelDict[(0, "tanhuang2")] = 5
labelDict[(0, "xuangua")] = 6


class WR603RDataStructure:
    """
    Data structure used to store data in a single npy file in memory.

    When initializing, all fields are default values, which need to be manually assigned later.
    """

    def __init__(self):
        # Sampling frequency, 100Hz for all samples
        self.frequency: int = 100
        # 0, 5, 10kg
        self.load: int = 0
        # Fault type, which can be "falan", "falan_2mm", "gunziguding", "gunzikasi_rightback", "gunzimosun",
        # "gunziqueshi", "gunziqueshi_rightback", "normal", "tanhuang", "tanhuang2", "xuangua"
        self.faultType: str = ""
        # Dict of vibration signal data.
        self.dictData: Dict[str, ndarray] = dict()
        # Type of sensors. 'v*' for wheel velocity, 'u*' for voltage, 'i*' for current,
        # 'a*' for acceleration, and 'w*' for angular velocity.
        self.sensors: List[str] = ['v1', 'v2', 'v3', 'v4', 'u1', 'u2', 'u3', 'u4', 'i1', 'i2', 'i3', 'i4',
                                   'wx', 'wy', 'wz', 'ax', 'ay', 'az']

    def printInfo(self):
        """
        Print some basic information of this object
        """
        print(
            'load: {},'.format(self.load),
            'fault type: {},'.format(self.faultType),
            'sensor numbers: {},'.format(len(self.dictData)),
            'data length (v1): {}'.format(len(self.dictData['v1']))
        )


def readFolder(folderName: str) -> WR603RDataStructure:
    """
    Read data from a single npz file.

    :param folderName: folder name
    :returns: an initialized WR603DataStructure object
    """
    robot603data = WR603RDataStructure()

    pattern = re.compile(r'^low_(-?\d+)kg_(.+)$')
    assert re.fullmatch(pattern, folderName), f"Invalid folder name: {folderName}"
    m = pattern.match(folderName)
    if m:
        robot603data.load = int(m.group(1))
        robot603data.faultType = m.group(2)

    fullPath = os.path.join(rootPath, folderName, "result.npy")
    fullData = numpy.load(fullPath)
    for i in range(18):
        robot603data.dictData[robot603data.sensors[i]] = fullData[:, i]

    # The data acquisition cables of i3 and i4 are reversed and need to be multiplied by -1
    # for sensor in ['i3', 'i4']:
    #     robot603data.dictData[sensor] *= -1

    return robot603data


def readAll() -> List[WR603RDataStructure]:
    """
    Read all readable data into memory.
    This means that all sensor data for all faults will be used.

    :return: List of WR603RDataStructure of all file
    """
    listData: List[WR603RDataStructure] = []
    for name in os.listdir(rootPath):
        if not os.path.isdir(os.path.join(rootPath, name)):
            continue
        listData.append(readFolder(name))
    return listData


def labeledFault(labelType: Union[str, List[str]], load: Union[int, List[int], None]) -> List[WR603RDataStructure]:
    """
    Read all data with one certain type of fault into memory.

    :param labelType: type of fault, both single str and list accepted.
    :param load: type of load, both single int and list accepted.
    :return: list of WR603RDataStructure
    """
    if type(labelType) is str:
        labelType = [labelType]

    if load is None:
        load = [0, 5, 10]
    elif type(load) is int:
        load = [load]

    listData: List[WR603RDataStructure] = []
    for name in os.listdir(rootPath):
        if not os.path.isdir(os.path.join(rootPath, name)):
            continue

        pattern = re.compile(r'^low_(-?\d+)kg_(.+)$')
        m = pattern.match(name)
        if m and int(m.group(1)) in load and m.group(2) in labelType:
            listData.append(readFolder(name))
    return listData


def serialize(wr: WR603RDataStructure, unusedSensor: Union[str, List[str], None] = None) -> RawSensorData:
    """
    serialize a WR603DataStructure object into a RawSensorData object.

    :param wr: a WR603DataStructure object
    :param unusedSensor: sensors that will be ignored, default None.
    :return: a RawSensorData object.
    """
    if unusedSensor is None:
        unusedSensor = []
    elif type(unusedSensor) is str:
        unusedSensor = [unusedSensor]

    listData = [wr.dictData[key] for key in wr.dictData.keys() if key not in unusedSensor]
    arrData = numpy.vstack(listData)
    return RawSensorData(arrData, labelDict[(wr.load, wr.faultType)])


def getAdjMatrix(unusedSensor: Union[str, List[str], None] = None) -> ndarray:
    """
    Get priority adjacency matrix of the set.

    :param unusedSensor: sensors that will be ignored, default None.
    :return: adjacency matrix.
    """
    allSensors = ['v1', 'v2', 'v3', 'v4', 'u1', 'u2', 'u3', 'u4', 'i1', 'i2', 'i3', 'i4',
                  'ax', 'ay', 'az', 'wx', 'wy', 'wz']
    conns: List[Tuple[str, str]] = [
        ('v1', 'v2'), ('v1', 'v3'), ('v1', 'v4'), ('v2', 'v3'), ('v2', 'v4'), ('v3', 'v4'),
        # ('u1', 'u2'), ('u1', 'u3'), ('u1', 'u4'), ('u2', 'u3'), ('u2', 'u4'), ('u3', 'u4'),
        # ('i1', 'i2'), ('i1', 'i3'), ('i1', 'i4'), ('i2', 'i3'), ('i2', 'i4'), ('i3', 'i4'),

        ('v1', 'u1'), ('v2', 'u2'), ('v3', 'u3'), ('v4', 'u4'),
        ('v1', 'i1'), ('v2', 'i2'), ('v3', 'i3'), ('v4', 'i4'),
        ('u1', 'i1'), ('u2', 'i2'), ('u3', 'i3'), ('u4', 'i4'),

        ('ax', 'ay'), ('ax', 'az'), ('ay', 'az'),
        ('wx', 'wy'), ('wx', 'wz'), ('wy', 'wz'),
        ('ax', 'wx'), ('ay', 'wy'), ('az', 'wz'),

        ('ax', 'v1'), ('ax', 'v2'), ('ax', 'v3'), ('ax', 'v4'),
        ('ay', 'v1'), ('ay', 'v2'), ('ay', 'v3'), ('ay', 'v4'),
        ('wz', 'v1'), ('wz', 'v2'), ('wz', 'v3'), ('wz', 'v4'),
    ]

    if unusedSensor is None:
        unusedSensor = []
    elif type(unusedSensor) is str:
        unusedSensor = [unusedSensor]
    usedSensor = [s for s in allSensors if s not in unusedSensor]

    matrix = numpy.eye(len(usedSensor))
    for n1, n2 in conns:
        if n1 in usedSensor and n2 in usedSensor:
            i = usedSensor.index(n1)
            j = usedSensor.index(n2)
            matrix[i][j] = matrix[j][i] = 1
    return matrix


if __name__ == '__main__':
    # Read all data
    datas = readAll()
    for data in datas:
        data.printInfo()
        raw = serialize(data)
        # Print rest number of sensors
        print(raw.numChannel)

    # Render the adjacency matrix
    # import matplotlib.pyplot as plt
    # import seaborn as sb
    # import _2_preprocessing.GraphUtils as G
    #
    # priorMatrix = getAdjMatrix()
    # # priorMatrix = G.degreeNorm2(getAdjMatrix())
    # print(priorMatrix)
    # sb.set(rc={"font.sans-serif": 'Times New Roman'})
    # sb.set(rc={"font.size": 12})
    # plt.figure(figsize=[10, 8])
    # cm = sb.heatmap(priorMatrix, annot=True, fmt=".2f", cmap='Blues', vmin=0, vmax=1)
    # cm.collections[0].colorbar.ax.tick_params(labelsize=24)
    # plt.xticks(fontsize=24)
    # plt.yticks(fontsize=24)
    # plt.savefig('./vis_603/prior.png')

    # Render wave imgs
    # import _7_visualization.WaveformVisualization as W
    # data = serialize(labeledFault("normal", 0)[0])
    # # data = N.rangeNormAuto(data, rangeMin=-1, rangeMax=1)
    #
    # colors = ['orange'] * 4 + ['r'] * 4 + ['g'] * 4 + ['c'] * 3 + ['purple'] * 3
    # for pos in numpy.arange(4000, 24000, 4000):
    #     for ch in range(18):
    #         slicedData = data.data[ch, pos:pos + 4001]
    #         # minVal = numpy.min(slicedData, keepdims=True)
    #         # maxVal = numpy.max(slicedData, keepdims=True)
    #         # slicedData = 2 * (slicedData - minVal) / (maxVal - minVal + 1e-8) - 1
    #
    #         W.singleSensor(slicedData, './vis_603r_18/{}'.format(pos), str(ch), colors[ch], False)

    # sensorGroups = [[0, 8, 4], [1, 9, 5], [2, 10, 6], [3, 11, 7], [12, 13, 14], [15, 16, 17]]
    # for pos in numpy.arange(2000, 22000, 2000):
    #     for sensers in sensorGroups:
    #         slicedData = data.data[sensers, pos:pos+501]
    #         minVal = numpy.min(slicedData, 1, keepdims=True)
    #         maxVal = numpy.max(slicedData, 1, keepdims=True)
    #         slicedData = 2 * (slicedData - minVal) / (maxVal - minVal) - 1
    #
    #         color = ['orange', 'green', 'violet'] if sensers[0] < 12 else ['red', 'gold', 'blue']
    #         legend = ['Velocity', 'Voltage', 'Current']
    #         if sensers[0] == 12:
    #             legend = ['Acceleration X', 'Acceleration Y', 'Acceleration Z']
    #         if sensers[0] == 15:
    #             legend = ['Angular velocity X', 'Angular velocity Y', 'Angular velocity Z']
    #
    #         W.multiSensor3D(slicedData, './vis_603a/{}'.format(pos), str(sensers), colorList=color, sensorNames=legend)
