import os
import numpy
from numpy import ndarray
from pathlib import Path
from typing import Union, List, Dict, Tuple

from GenericDataStructures import RawSensorData

# Absolute root path
rootPath: str = os.path.join(Path(__file__).parent.parent, '_0_rawdata', 'WR2021')


class WRDataStructure:
    """
    Data structure used to store data in a single txt file in memory.

    When initializing, all fields are default values, which need to be manually assigned later.
    """

    def __init__(self):
        # Sampling frequency, 100Hz for all samples
        self.frequency: int = 100
        # Fault type, which can be 1 for Motor gearbox tooth broken, 2 for Motor gearbox tooth surface wear,
        # 3 for Wheel losing roller, 4 for Shock absorber spring fail, and 5 for Shock absorber loosening.
        self.faultType: int = -1
        # Dict of vibration signal data.
        self.dictData: Dict[str, ndarray] = dict()
        # Type of sensors. 'v*' for wheel velocity, 'E*' for Encoder pulse, 'T*' for Motor torque,
        # 'a*' for acceleration, and 'w*' for angular velocity.
        self.sensors: List[str] = ['v1', 'v2', 'v3', 'v4', 'E1', 'E2', 'E3', 'E4', 'T1', 'T2', 'T3', 'T4',
                                   'ax', 'ay', 'az', 'wx', 'wy', 'wz']

    def printInfo(self):
        """
        Print some basic information of this object
        """
        print(
            'fault type: {},'.format(self.faultType),
            'sensor numbers: {},'.format(len(self.dictData)),
            'data length (v1): {}'.format(len(self.dictData['v1']))
        )


def readFile(fileName: str) -> WRDataStructure:
    """
    Read data from a single txt file.

    :param fileName: file name
    :returns: an initialized WRDataStructure object
    """
    robot2021data = WRDataStructure()

    if 'duanchi' in fileName:
        robot2021data.faultType = 1
    elif 'jianzhen' in fileName:
        robot2021data.faultType = 4
    elif 'lunzi' in fileName:
        robot2021data.faultType = 3
    elif 'mosun' in fileName:
        robot2021data.faultType = 2
    elif 'songdong' in fileName:
        robot2021data.faultType = 5
    elif 'normal' in fileName:
        robot2021data.faultType = 0
    else:
        print('Unresolvable name: ' + fileName)

    fullPath = os.path.join(rootPath, fileName)
    fullData = numpy.genfromtxt(fullPath, delimiter=' ')
    for i in range(18):
        robot2021data.dictData[robot2021data.sensors[i]] = fullData[:, i]

    return robot2021data


def readAll() -> List[WRDataStructure]:
    """
    Read all readable data into memory.
    This means that all sensor data for all faults will be used.

    :return: List of WRDataStructure of all file
    """
    listData: List[WRDataStructure] = []
    for name in os.listdir(rootPath):
        listData.append(readFile(name))
    return listData


def labeledFault(labelType: Union[int, List[int]]) -> List[WRDataStructure]:
    """
    Read all data with one certain type of fault into memory.

    :param labelType: type of fault, 0-5 (0 for baseline), both single int and list accepted.
    :return: list of WRDataStructure (actually 2 files in total)
    """
    if type(labelType) is int:
        labelType = [labelType]
    return [x for x in readAll() if x.faultType in labelType]


def serialize(wr: WRDataStructure, unusedSensor: Union[str, List[str], None] = None) -> RawSensorData:
    """
    serialize a WRDataStructure object into a RawSensorData object.

    :param wr: a WRDataStructure object
    :param unusedSensor: sensors that will be ignored, default None.
    :return: a RawSensorData object.
    """
    if unusedSensor is None:
        unusedSensor = []
    elif type(unusedSensor) is str:
        unusedSensor = [unusedSensor]

    listData = [wr.dictData[key] for key in wr.dictData.keys() if key not in unusedSensor]
    arrData = numpy.vstack(listData)
    return RawSensorData(arrData, wr.faultType)


def getAdjMatrix(unusedSensor: Union[str, List[str], None] = None) -> ndarray:
    """
    Get priority adjacency matrix of the set.

    :param unusedSensor: sensors that will be ignored, default None.
    :return: adjacency matrix.
    """
    allSensors = ['v1', 'v2', 'v3', 'v4', 'E1', 'E2', 'E3', 'E4', 'T1', 'T2', 'T3', 'T4',
                  'ax', 'ay', 'az', 'wx', 'wy', 'wz']
    conns: List[Tuple[str, str]] = [
        ('v1', 'v2'), ('v1', 'v3'), ('v1', 'v4'), ('v2', 'v3'), ('v2', 'v4'), ('v3', 'v4'),
        ('v1', 'E1'), ('v2', 'E2'), ('v3', 'E3'), ('v4', 'E4'),
        ('ax', 'T1'), ('ax', 'T2'), ('ax', 'T3'), ('ax', 'T4'),
        ('ay', 'T1'), ('ay', 'T2'), ('ay', 'T3'), ('ay', 'T4'),
        ('wz', 'v1'), ('wz', 'v2'), ('wz', 'v3'), ('wz', 'v4'),
        ('wz', 'T1'), ('wz', 'T2'), ('wz', 'T3'), ('wz', 'T4')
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
    # datas = readAll()
    # for data in datas:
    #     data.printInfo()
    #     # Delete 4 sensors that have a negative impact on diagnosis
    #     raw = serialize(data, ['E1', 'E2', 'E3', 'E4'])
    #     # Print rest number of sensors
    #     print(raw.numChannel)

    # Render the adjacency matrix
    import matplotlib.pyplot as plt
    import seaborn as sb
    import _2_preprocessing.GraphUtils as G
    priorMatrix = G.degreeNorm2(getAdjMatrix())
    noiseMatrix = G.degreeNorm2(numpy.eye(18) + G.genRandomGraph(18, prob=0.25))
    # priorMatrix = 0.6 * priorMatrix + 0.4 * noiseMatrix
    print(priorMatrix)
    sb.set(rc={"font.sans-serif": 'Times New Roman'})
    sb.set(rc={"font.size": 12})
    plt.figure(figsize=[10, 8])
    cm = sb.heatmap(priorMatrix, annot=True, fmt=".2f", cmap='Blues', vmin=0, vmax=.3)
    cm.collections[0].colorbar.ax.tick_params(labelsize=24)
    plt.xticks(fontsize=24)
    plt.yticks(fontsize=24)
    plt.savefig('./vis/prior.png')

    # Render wave imgs
    # import _7_visualization.WaveformVisualization as W
    # data = serialize(labeledFault(0)[0])
    # # data = N.rangeNormAuto(data, rangeMin=-1, rangeMax=1)
    #
    # sensorGroups = [[0, 8, 4], [1, 9, 5], [2, 10, 6], [3, 11, 7], [12, 13, 14], [15, 16, 17]]
    # for pos in numpy.arange(2000, 22000, 2000):
    #     for sensers in sensorGroups:
    #         slicedData = data.data[sensers, pos:pos+501]
    #         minVal = numpy.min(slicedData, 1, keepdims=True)
    #         maxVal = numpy.max(slicedData, 1, keepdims=True)
    #         slicedData = 2 * (slicedData - minVal) / (maxVal - minVal) - 1
    #
    #         color = ['orange', 'green', 'violet'] if sensers[0] < 12 else ['red', 'gold', 'blue']
    #         legend = ['Velocity', 'Motor torque', 'Encoder pulse']
    #         if sensers[0] == 12:
    #             legend = ['Acceleration X', 'Acceleration Y', 'Acceleration Z']
    #         if sensers[0] == 15:
    #             legend = ['Angular velocity X', 'Angular velocity Y', 'Angular velocity Z']
    #
    #         W.multiSensor3D(slicedData, './vis/{}'.format(pos), str(sensers), colorList=color, sensorNames=legend)
