import os
import numpy
from numpy import ndarray
from pathlib import Path
from typing import Union, List, Dict, Tuple

from GenericDataStructures import RawSensorData
from _1_dataloading.WR603ADataManager import WR603DataStructure

# Absolute root path
rootPath: str = os.path.join(Path(__file__).parent.parent, '_0_rawdata', 'WR603Beta')


def readFile(fileName: str) -> WR603DataStructure:
    """
    Read data from a single npz file.

    :param fileName: file name
    :returns: an initialized WR603DataStructure object
    """
    robot603data = WR603DataStructure()

    if 'falan' in fileName:
        robot603data.faultType = 1
    elif 'gunzi' in fileName:   # no roller missing fault, this is roller wear.
        robot603data.faultType = 2
    elif 'tanhuang' in fileName:
        robot603data.faultType = 3
    elif 'xuangua' in fileName:
        robot603data.faultType = 4
    elif 'normal' in fileName:
        robot603data.faultType = 0
    else:
        print('Unresolvable name: ' + fileName)

    fullPath = os.path.join(rootPath, fileName)
    fullData = numpy.load(fullPath)
    # if fullData.keys().__contains__('information'):
    #     print(fullData['information'])
    for i in range(18):
        robot603data.dictData[robot603data.sensors[i]] = fullData['data'][:, i]

    return robot603data


def readAll() -> List[WR603DataStructure]:
    """
    Read all readable data into memory. (Usually useless)

    :return: List of WR603DataStructure of all file
    """
    listData: List[WR603DataStructure] = []
    for name in os.listdir(rootPath):
        listData.append(readFile(name))
    return listData


def readTrain(condition: Union[str, None]) -> List[WR603DataStructure]:
    """
    Read training data into memory.

    :param condition: working condition of the robot, can be 'high' or 'low' or None for all conditions.
    :return: List of WR603DataStructure of all file
    """
    if condition is not None:
        assert condition in ['high', 'low']

    listData: List[WR603DataStructure] = []
    for name in os.listdir(rootPath):
        if '1' in name and (condition is None or condition in name):
            listData.append(readFile(name))
    return listData


def readTest(condition: Union[str, None]) -> List[WR603DataStructure]:
    """
    Read testing data into memory.

    :param condition: working condition of the robot, can be 'high' or 'low' or None for all conditions.
    :return: List of WR603DataStructure of all file
    """
    if condition is not None:
        assert condition in ['high', 'low']

    listData: List[WR603DataStructure] = []
    for name in os.listdir(rootPath):
        if '2' in name and (condition is None or condition in name):
            listData.append(readFile(name))
    return listData


def serialize(wr: WR603DataStructure, unusedSensor: Union[str, List[str], None] = None) -> RawSensorData:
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
    return RawSensorData(arrData, wr.faultType)


if __name__ == '__main__':
    # print some basic info
    dataTrain = readTrain('high')
    dataTest = readTest('high')

    for data in dataTrain:
        data.printInfo()
        raw = serialize(data)
        # Print rest number of sensors
        print(raw.numChannel)

    print('---')

    for data in dataTest:
        data.printInfo()
        raw = serialize(data)
        # Print rest number of sensors
        print(raw.numChannel)
