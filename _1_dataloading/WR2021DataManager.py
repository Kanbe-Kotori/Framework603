import os
import numpy
from numpy import ndarray
from pathlib import Path
from typing import Union, List, Dict, Tuple

from GenericDataStructures import RawSensorData

# Absolute root path
rootPath: str = os.path.join(Path(__file__).parent.parent, '_0_rawdata', 'WR2021')


class WR2021DataStructure:
    """
    Data structure used to store data in a single txt file in memory.

    When initializing, all fields are default values, which need to be manually assigned later.
    """

    def __init__(self):
        # Sampling frequency, 100Hz for all samples
        self.frequency = 100
        # Fault type, which can be 1 for Motor gearbox tooth broken, 2 for Motor gearbox tooth surface wear,
        # 3 for Wheel losing roller, 4 for Shock absorber spring fail, and 5 for Shock absorber loosening.
        self.faultType: int = -1
        # Dict of vibration signal data.
        self.dictData: Dict[str, ndarray] = dict()
        # type of sensors. 'v*' for wheel velocity, 'E*' for Encoder pulse, 'T*' for Motor torque,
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


def readFile(fileName: str) -> WR2021DataStructure:
    """
    Read data from a single txt file.

    :param fileName: file name
    :returns: an initialized Robot2021Data object
    """
    robot2021data = WR2021DataStructure()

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


def readAll() -> List[WR2021DataStructure]:
    """
    Read all readable data into memory.
    This means that all sensor data for all faults will be used.

    :return: List of Robot2021Data of all file
    """
    listData: List[WR2021DataStructure] = []
    for name in os.listdir(rootPath):
        listData.append(readFile(name))
    return listData


def labeledFault(labelType: Union[int, List[int]]) -> List[WR2021DataStructure]:
    """
    Read all data with one certain type of fault into memory.

    :param labelType: type of fault, 0-5 (0 for baseline), both single int and list accepted.
    :return: list of Bearing6205Data (actually 2 files in total)
    """
    if type(labelType) is int:
        labelType = [labelType]
    return [x for x in readAll() if x.faultType in labelType]


def serialize(wr2021: WR2021DataStructure, unusedSensor: Union[str, List[str], None] = None) -> RawSensorData:
    """
    serialize a WR2021DataStructure object into a RawSensorData object.

    :param wr2021: a WR2021DataStructure object
    :param unusedSensor: sensors that will be ignored, default None.
    :return: a RawSensorData object.
    """
    if unusedSensor is None:
        unusedSensor = []
    elif type(unusedSensor) is str:
        unusedSensor = [unusedSensor]

    listData = [wr2021.dictData[key] for key in wr2021.dictData.keys() if key not in unusedSensor]
    arrData = numpy.vstack(listData)
    return RawSensorData(arrData, wr2021.faultType)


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
    datas = readAll()
    for data in datas:
        data.printInfo()
        # Delete 4 sensors that have a negative impact on diagnosis
        raw = serialize(data, ['E1', 'E2', 'E3', 'E4'])
        # Print rest number of sensors
        print(raw.numChannel)

    # Print adjacency matrix
    print(getAdjMatrix())
