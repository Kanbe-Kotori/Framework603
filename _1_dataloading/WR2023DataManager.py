import os
import numpy
from numpy import ndarray
from pathlib import Path
from typing import Union, List, Dict, Tuple

from _1_dataloading.WR2021DataManager import WRDataStructure
from GenericDataStructures import RawSensorData

# Absolute root path
rootPath: str = os.path.join(Path(__file__).parent.parent, '_0_rawdata', 'WR2023')


def readFile(fileName: str) -> WRDataStructure:
    """
    Read data from a single txt file.

    :param fileName: file name
    :returns: an initialized Robot2021Data object
    """
    robot2021data = WRDataStructure()

    if '1_absorber_fail' in fileName:
        robot2021data.faultType = 1
    elif '1_gearbox_wear' in fileName:
        robot2021data.faultType = 2
    elif '2_roller_losing' in fileName:
        robot2021data.faultType = 3
    elif '2_tooth_broken' in fileName:
        robot2021data.faultType = 4
    elif '3_roller_losing' in fileName:
        robot2021data.faultType = 5
    elif '4_absorber_fail' in fileName:
        robot2021data.faultType = 6
    elif '4_tooth_broken' in fileName:
        robot2021data.faultType = 7
    elif 'normal' in fileName:
        robot2021data.faultType = 0
    else:
        print('Unresolvable name: ' + fileName)

    fullPath = os.path.join(rootPath, fileName)
    fullData = numpy.genfromtxt(fullPath, delimiter=',')
    for i in range(18):
        robot2021data.dictData[robot2021data.sensors[i]] = fullData[:, i]

    return robot2021data


def readAll() -> List[WRDataStructure]:
    """
    Read all readable data into memory. Normally useless in this manager.

    :return: List of WRDataStructure of all file
    """
    listData: List[WRDataStructure] = []
    for name in os.listdir(rootPath):
        listData.append(readFile(name))
    return listData


def readTrain(labelType: Union[int, List[int], None] = None) -> List[WRDataStructure]:
    """
    Read all train data into memory.

    :param labelType: type of fault, 0-7 (0 for baseline).
        Single int, list[int], None are accepted. Default None for all types of label.
    :return: List of WRDataStructure of all file
    """
    listData: List[WRDataStructure] = []
    for name in os.listdir(rootPath):
        if 'train' in name:
            listData.append(readFile(name))

    if labelType is None:
        return listData
    elif type(labelType) is int:
        labelType = [labelType]
    return [x for x in listData if x.faultType in labelType]


def readTest(labelType: Union[int, List[int], None] = None) -> List[WRDataStructure]:
    """
    Read all test data into memory.

    :param labelType: type of fault, 0-7 (0 for baseline).
        Single int, list[int], None are accepted. Default None for all types of label.
    :return: List of WRDataStructure of all file
    """
    listData: List[WRDataStructure] = []
    for name in os.listdir(rootPath):
        if 'test' in name:
            listData.append(readFile(name))

    if labelType is None:
        return listData
    elif type(labelType) is int:
        labelType = [labelType]
    return [x for x in listData if x.faultType in labelType]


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


def getDataRange() -> Tuple[ndarray, ndarray]:
    rangeMin = numpy.array([-1600.]*4 + [0.] *  4 + [-3.]*4 + [-0.15]*3 + [-5.]*2 + [-70]).reshape([-1, 1])
    rangeMax = numpy.array([ 1600.]*4 + [8191.]*4 + [ 3.]*4 + [ 0.15]*3 + [ 5.]*2 + [ 70]).reshape([-1, 1])
    return rangeMin, rangeMax


if __name__ == '__main__':
    # Read all data
    datas = readAll()
    for data in datas:
        data.printInfo()
        # Delete 4 sensors that have a negative impact on diagnosis
        raw = serialize(data, ['E1', 'E2', 'E3', 'E4'])
        # Print rest number of sensors
        print(raw.numChannel)
