import os
import numpy
from numpy import ndarray
from pathlib import Path
from typing import Union, List

from GenericDataStructures import RawSensorData

# Absolute root path
rootPath: str = os.path.join(Path(__file__).parent.parent, '_0_rawdata', 'HD03X')


class HD03XDataStructure:
    """
    Data structure used to store data in a single csv file in memory.

    When initializing, all fields are default values, which need to be manually assigned later.
    """

    def __init__(self):
        # The secondary path under '_0_rawdata/HD03X/' where the file is located
        self.path: str = ''
        # Sampling frequency, 8kHz for all samples
        self.frequency: int = 8192
        # Fault type, which can be 1 for rolling element wear fault, 2 for inner race wear fault,
        # 3 for outer race crack fault, and 4 for outer race wear fault.
        self.faultType: int = -1
        # List of vibration signal data.
        self.listVB: ndarray = numpy.array([])
        # List of data for the other four types of signals, which may include temperature.
        # I also want to know what these 5 columns represent, but the dataset provider cannot remember. LOL
        self.list2: ndarray = numpy.array([])
        self.list3: ndarray = numpy.array([])
        self.list4: ndarray = numpy.array([])
        self.list5: ndarray = numpy.array([])
        self.list6: ndarray = numpy.array([])
        # Operating condition (rotational speed) of the bearing.
        self.rpm: float = 2000

    def printInfo(self):
        """
        Print some basic information of this object
        """
        print(
            'fault type: {},'.format(self.faultType),
            'data length: {},'.format(len(self.listVB)),
            'path: {}.'.format(self.path)
        )


def readFile(path: str, fileName: str) -> HD03XDataStructure:
    """
    Read data from a single csv file.

    :param path: secondary directory where the file is located
    :param fileName: file name
    :returns: an initialized HD03XDataStructure object
    """
    hd03xData = HD03XDataStructure()
    hd03xData.path = path + "/" + fileName

    for i in range(1, 5):
        if str(i) in path:
            hd03xData.faultType = i

    if hd03xData.faultType == -1:
        hd03xData.faultType = 0

    fullPath = os.path.join(rootPath, path, fileName)
    data = numpy.loadtxt(fullPath, delimiter=',', skiprows=5)

    hd03xData.listVB = data[:, 0]
    hd03xData.list2 = data[:, 1]
    hd03xData.list3 = data[:, 2]
    hd03xData.list4 = data[:, 3]
    hd03xData.list5 = data[:, 4]
    hd03xData.list6 = data[:, 5]

    return hd03xData


def readAll() -> List[HD03XDataStructure]:
    """
    Read all readable data into memory.
    Unlike a large number of complex files in the CWRU dataset,this method of reading all can be used directly.

    :return: List of HD03XDataStructure of all file
    """
    listData: List[HD03XDataStructure] = []
    for folder in os.listdir(rootPath):
        fullPath: str = os.path.join(rootPath, folder)
        if os.path.isdir(fullPath):
            for name in os.listdir(fullPath):
                listData.append(readFile(folder, name))
    return listData


def labeledFault(labelType: Union[int, List[int]]) -> List[HD03XDataStructure]:
    """
    Read all data of some fault type(s) into memory.

    :param labelType: type of fault, 0-4 (0 for baseline), both single int and list accepted.
    :return: list of HD03XDataStructure (actually 2 files in total)
    """
    listData: List[HD03XDataStructure] = []
    if type(labelType) is int:
        labelType = [labelType]
    for fault in labelType:
        path = 'fault' + str(fault) if fault > 0 else 'normal'
        fullPath = os.path.join(rootPath, path)
        for name in os.listdir(fullPath):
            listData.append(readFile(path, name))

    return listData


def serializeVB(hd03x: HD03XDataStructure) -> RawSensorData:
    """
    Serialize a HD03XDataStructure object into generic format.
    Only listVB is used.

    :param hd03x: a HD03XDataStructure object.
    :return: a RawSensorData object.
    """
    return RawSensorData(hd03x.listVB, hd03x.faultType)


def serializeAll(hd03x: HD03XDataStructure) -> RawSensorData:
    """
    Serialize a HD03XDataStructure object into generic format.
    All data will be used.

    :param hd03x: a HD03XDataStructure object.
    :return: a RawSensorData object.
    """
    arr: ndarray = numpy.vstack([hd03x.listVB, hd03x.list2, hd03x.list3, hd03x.list4, hd03x.list5, hd03x.list6])
    return RawSensorData(arr, hd03x.faultType)


if __name__ == '__main__':
    # Read all data
    datas = readAll()
    for data in datas:
        data.printInfo()
        # serialize data
        raw = serializeVB(data)
        # Print data length
        print(raw.data.shape)
