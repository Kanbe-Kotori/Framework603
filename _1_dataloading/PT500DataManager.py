import os
import numpy
from numpy import ndarray
import scipy
from pathlib import Path
from typing import Union, List

from GenericDataStructures import RawSensorData

# Absolute root path
rootPath: str = os.path.join(Path(__file__).parent.parent, '_0_rawdata', 'PT500mini')


class PT500DataStructure:
    """
    Data structure used to store data in a single csv file in memory.

    When initializing, all fields are default values, which need to be manually assigned later.
    """

    def __init__(self):
        # The secondary path under '_0_rawdata/PT500mini/' where the file is located
        self.path = ""
        # Sampling frequency, 10kHz for all samples
        self.frequency = 10000
        # Fault type, which can be 1 for ball fault (B), 2 for comprehensive fault (C),
        # 3 for inner fault (I), and 4 for outer fault (O).
        self.faultType: int = -1
        # List of vibration signal data.
        self.listData: ndarray = numpy.array([])
        # Operating condition (rotational speed) of the bearing, currently including 3 types: 800, 1000, 1200.
        self.rpm: float = -1

    def printInfo(self):
        """
        Print some basic information of this object
        """
        print(
            'fault type: {},'.format(self.faultType),
            'rpm: {},'.format(self.rpm),
            'data length: {},'.format(len(self.listData)),
            'path: {},'.format(self.path)
        )


def readFile(path: str, fileName: str) -> PT500DataStructure:
    """
    Read data from a single mat file.

    :param path: secondary directory where the file is located
    :param fileName: file name
    :returns: an initialized PT500DataStructure object
    """
    pt500 = PT500DataStructure()
    pt500.path = path + "/" + fileName

    if '800' in fileName:
        pt500.rpm = 800
    elif '1000' in fileName:
        pt500.rpm = 1000
    elif '1200' in fileName:
        pt500.rpm = 1200
    elif '1600' in fileName:
        pt500.rpm = 1600
    elif '2000' in fileName:
        pt500.rpm = 2000
    elif '2400' in fileName:
        pt500.rpm = 2400

    if 'B' in fileName:
        pt500.faultType = 1
    elif 'C' in fileName:
        pt500.faultType = 2
    elif 'I' in fileName:
        pt500.faultType = 3
    elif 'O' in fileName:
        pt500.faultType = 4
    elif 'T' in fileName:
        pt500.faultType = 5
    else:
        pt500.faultType = 0

    mat: dict[str, numpy.ndarray] = scipy.io.loadmat(os.path.join(rootPath, path, fileName))

    for (key, value) in mat.items():
        if 'Data0' in key:
            pt500.listData = value.reshape(-1)

    return pt500


def readAll() -> List[PT500DataStructure]:
    """
    Read all readable data into memory.
    In the data read by this method, bearings at various rotational speeds are mixed, which is not recommended.

    :return: List of PT500DataStructure of all file
    """
    listData: List[PT500DataStructure] = []
    for folder in os.listdir(rootPath):
        fullPath: str = os.path.join(rootPath, folder)
        if os.path.isdir(fullPath):
            for name in os.listdir(fullPath):
                listData.append(readFile(folder, name))
    return listData


def genericSet(rpm: int, aux=False) -> List[PT500DataStructure]:
    """
    Read all readable data of a given rpm into memory.

    :param rpm: rpm used. Can be 800/1000/1200/1600/2000/2400.
    :param aux: Data collected at main bearing or auxiliary bearing, False for main.
    :return: List of PT500DataStructure of all file
    """
    listData: List[PT500DataStructure] = []

    folder = str(rpm) + 'r'
    if aux:
        folder = 'aux_'+folder
    fullPath: str = os.path.join(rootPath, folder)
    if os.path.isdir(fullPath):
        for name in os.listdir(fullPath):
            listData.append(readFile(folder, name))

    return listData


def labeledFault(rpm: int, labelType: Union[int, List[int]], aux=False) -> List[PT500DataStructure]:
    """
    Read all data of some fault type(s) into memory.

    :param rpm: rpm used. Can be 800/1000/1200/1600/2000/2400.
    :param labelType: type of fault, 0-5 (0 for baseline), both single int and list accepted.
    :param aux: Data collected at main bearing or auxiliary bearing, False for main.
    :return: list of PT500DataStructure (actually 2 files in total)
    """
    listData: List[PT500DataStructure] = []
    if type(labelType) is int:
        labelType = [labelType]

    label2Str: List[str] = ['N', 'B', 'C', 'I', 'O', 'T']
    labelType = [label2Str[i] for i in labelType]

    folder = str(rpm) + 'r'
    if aux:
        folder = 'aux_'+folder
    fullPath: str = os.path.join(rootPath, folder)
    if os.path.isdir(fullPath):
        for name in os.listdir(fullPath):
            for singleLabelType in labelType:
                if singleLabelType in name:
                    listData.append(readFile(folder, name))

    return listData


def serialize(pt500: PT500DataStructure) -> RawSensorData:
    """
    Serialize a PT500DataStructure object into generic format.
    Only listDE is used.

    :param pt500: a PT500Data object.
    :return: a RawSensorData object.
    """
    return RawSensorData(pt500.listData, pt500.faultType)


if __name__ == '__main__':
    # Read all data
    datas = readAll()
    for data in datas:
        data.printInfo()
        # serialize data
        raw = serialize(data)
        # Print data length
        print(raw.data.shape)
