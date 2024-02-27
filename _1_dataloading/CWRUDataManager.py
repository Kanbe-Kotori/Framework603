import os
import numpy
from numpy import ndarray
import scipy
from pathlib import Path
from typing import Union, List

from GenericDataStructures import RawSensorData

# Absolute root path
rootPath: str = os.path.join(Path(__file__).parent.parent, '_0_rawdata', 'cwru')


class CWRUDataStructure:
    """
    Data structure used to store data in a single mat file in memory.

    When initializing, all fields are default values, which need to be manually assigned later.
    """

    def __init__(self):
        # The secondary path under '_0_rawdata/cwru/' where the file is located
        self.secondaryPath: str = ''
        # Sampling frequency, 12k or 48k
        self.frequency: int = -1
        # Fault type, which can be 'IR' for inner race fault, 'OR' for outer race fault, and 'B' for ball fault.
        self.faultType: str = ''
        # Fault Depth
        self.faultDepth: int = -1
        # Position of the outer race fault. Can be 3/6/12.
        self.faultPosOR: int = -1
        # Operating condition (load) of the bearing.
        self.load: int = -1
        # 3 columns with different information in the raw data.
        # Usually only listDE is used.
        self.listDE: ndarray = numpy.array([])
        self.listFE: ndarray = numpy.array([])
        self.listBA: ndarray = numpy.array([])
        # Operating condition (rotational speed) of the bearing.
        self.rpm: float = -1

    def getLabel(self) -> int:
        """
        Get label according to fault type and fault depth.

        :returns: 0 for normal data, 1-9 for fault data, and 28 for unused 28 mils fault data.
        """
        if self.faultDepth == 28:
            return 28
        if self.faultType == "B":
            return int(self.faultDepth / 7)
        if self.faultType == "IR":
            return int(self.faultDepth / 7 + 3)
        if self.faultType == "OR":
            return int(self.faultDepth / 7 + 6)
        return 0

    def printInfo(self):
        """
        Print some basic information of the data structure
        """
        print(
            'frequency: {},'.format(self.frequency),
            'load: {},'.format(self.load),
            'rpm: {},'.format(self.rpm),
            'fault label: {},'.format(self.getLabel()),
            'data shape (DE): {},'.format(self.listDE.shape),
            'path: {}.'.format(self.secondaryPath)
        )

    def pooling(self):
        """
        Call averPooling4x(). Valid for only objects with frequency of 48k.

        :returns: self, for chain programming.
        """
        assert self.frequency == 48000
        self.listDE = averPooling4x(self.listDE)
        self.listFE = averPooling4x(self.listFE)
        self.listBA = averPooling4x(self.listBA)
        self.frequency = 12000
        return self


def averPooling4x(arr: ndarray) -> ndarray:
    """
    Perform a 4-in-1 averaging pooling on the input list,
    which is used to convert the data with a sampling frequency of 48khz to 12khz.

    :param arr: 48khz data
    :returns: 12khz data
    """
    newLength: int = len(arr) // 4
    arr = arr[:newLength * 4].reshape(-1, 4)
    return numpy.mean(arr, axis=1)


def readFile(secondaryPath: str, fileName: str) -> CWRUDataStructure:
    """
    Read data from a single mat file.

    :param secondaryPath: secondary path of the file read.
    :param fileName: file name.
    :returns: an initialized CWRUDataStructure object.
    """
    cwruData: CWRUDataStructure = CWRUDataStructure()
    cwruData.secondaryPath = secondaryPath + "/" + fileName

    if '12k' in fileName:
        cwruData.frequency = 12000
    else:
        cwruData.frequency = 48000

    if '_B' in fileName:
        cwruData.faultType = 'B'
    elif '_IR' in fileName:
        cwruData.faultType = 'IR'
    elif '_OR' in fileName:
        cwruData.faultType = 'OR'
    else:
        cwruData.faultType = 'Normal'

    if '028' in fileName:
        cwruData.faultDepth = 28
    elif '021' in fileName:
        cwruData.faultDepth = 21
    elif '014' in fileName:
        cwruData.faultDepth = 14
    elif '007' in fileName:
        cwruData.faultDepth = 7

    if '_0_' in fileName:
        cwruData.load = 0
    elif '_1_' in fileName:
        cwruData.load = 1
    elif '_2_' in fileName:
        cwruData.load = 2
    elif '_3_' in fileName:
        cwruData.load = 3

    if '@3' in fileName:
        cwruData.faultPosOR = 3
    elif '@6' in fileName:
        cwruData.faultPosOR = 6
    elif '@12' in fileName:
        cwruData.faultPosOR = 12

    mat: dict[str, ndarray] = scipy.io.loadmat(os.path.join(rootPath, secondaryPath, fileName))

    for (key, value) in mat.items():
        if '_DE_' in key:
            cwruData.listDE = value.squeeze()
        if '_FE_' in key:
            cwruData.listFE = value.squeeze()
        if '_BA_' in key:
            cwruData.listBA = value.squeeze()
        if 'RPM' in key:
            cwruData.rpm = value[0][0]

    return cwruData


def readAll() -> List[CWRUDataStructure]:
    """
    Read all readable data into memory. (Usually useless)

    :return: List of CWRUDataStructure from all files.
    """
    listData: List[CWRUDataStructure] = []
    for folder in os.listdir(rootPath):
        fullPath: str = os.path.join(rootPath, folder)
        if os.path.isdir(fullPath):
            for name in os.listdir(fullPath):
                listData.append(readFile(folder, name))
    return listData


def general12kSet(load: int) -> List[CWRUDataStructure]:
    """
    Read all data of a general 12k dataset of a certain load into memory.
    Thus, only data with depth of 7-21, and OR fault data with fault pos in 6 is accepted.
    Normal data with frequency of 48k will be pooled.

    :param load: filter of load, can be 0-3. Not to use 0, because the normal data of 0 load is shorter.
    :return: List of CWRUDataStructure of all legal file.
    """
    listData: List[CWRUDataStructure] = []
    normalPath = os.path.join(rootPath, 'normal_48k')
    for name in os.listdir(normalPath):
        cwruData = readFile('normal_48k', name)
        if cwruData.load == load:
            listData.append(cwruData.pooling())

    _12kPath = os.path.join(rootPath, 'fault_12k_de')
    for name in os.listdir(_12kPath):
        cwruData = readFile('fault_12k_de', name)
        if cwruData.load == load and cwruData.getLabel() in range(10) and cwruData.faultPosOR in {-1, 6}:
            listData.append(cwruData)

    assert len(listData) > 0
    return listData


def general48kSet(load: int) -> List[CWRUDataStructure]:
    """
    Read all data of a general 48k dataset of a certain load into memory.
    Thus, only data with depth of 7-21, and OR fault data with fault position in 6 is accepted.

    :param load: filter of load, can be 0-3. 2 and 3 are preferred, otherwise fault 0 or 5 is shorter.
    :return: list of CWRUDataStructure of all legal file.
    """
    listData: List[CWRUDataStructure] = []
    normalPath = os.path.join(rootPath, 'normal_48k')
    for name in os.listdir(normalPath):
        cwruData = readFile('normal_48k', name)
        if cwruData.load == load:
            listData.append(cwruData)

    _48kPath = os.path.join(rootPath, 'fault_48k_de')
    for name in os.listdir(_48kPath):
        cwruData = readFile('fault_48k_de', name)
        if cwruData.load == load and cwruData.getLabel() in range(10) and cwruData.faultPosOR in {-1, 6}:
            listData.append(cwruData)

    assert len(listData) > 0
    return listData


def baseline(load: int, pooling: bool = True) -> CWRUDataStructure:
    """
    Read the baseline data of the specified load into memory.

    :param load: filter of load.
    :param pooling: whether to do averPooling4x, default True.
    :return: a CWRUDataStructure.
    """
    path = os.path.join(rootPath, 'normal_48k')
    for name in os.listdir(path):
        cwruData = readFile('normal_48k', name)
        if cwruData.load == load:
            if pooling:
                return cwruData.pooling()
            else:
                return cwruData
    raise Exception('No valid file found.')


def labeledFault(load: int, labelType: Union[int, List[int]], freq: str) -> List[CWRUDataStructure]:
    """
    Read all data of the specified load of some fault type(s) into memory.
    For OR fault data, only those with fault position in 6 are accepted.

    :param load: filter of load.
    :param labelType: type of fault, 1-9, both single int and list accepted.
    :param freq: type of frequency,'12k' or '48k'.
    :return: list of CWRUDataStructure of all legal file.
    """
    listData: List[CWRUDataStructure] = []
    if type(labelType) is int:
        labelType = [labelType]
    path = os.path.join(rootPath, 'fault_' + freq + '_de')
    for name in os.listdir(path):
        cwruData = readFile('fault_' + freq + '_de', name)
        if cwruData.load == load and cwruData.getLabel() in labelType and cwruData.faultPosOR in {-1, 6}:
            listData.append(cwruData)

    assert len(listData) > 0
    return listData


def serializeDE(cwru: CWRUDataStructure) -> RawSensorData:
    """
    Serialize a CWRUDataStructure object into generic format.
    Only listDE is used.

    :param cwru: a CWRUDataStructure object.
    :return: a RawSensorData object.
    """
    return RawSensorData(cwru.listDE, cwru.getLabel())


def serializeAll(cwru: CWRUDataStructure) -> RawSensorData:
    """
    Serialize a CWRUDataStructure object into generic format.
    All data will be used.

    :param cwru: a CWRUDataStructure object.
    :return: a RawSensorData object.
    """
    arr: ndarray = numpy.vstack([cwru.listDE, cwru.listFE, cwru.listBA])
    return RawSensorData(arr, cwru.getLabel())


if __name__ == '__main__':
    # Label 0 in load 0 is shorter
    # for data in general12kSet(load=0):
    #     data.printInfo()

    # Label 5 in load 1 is shorter
    for data in general48kSet(load=1):
        data.printInfo()
        # serialize data
        raw = serializeDE(data)
        # Print data length
        print(raw.data.shape)
