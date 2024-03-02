import os
import numpy
import scipy
from numpy import ndarray
from pathlib import Path
from typing import Union, List, Dict, Tuple

import _1_dataloading.PT500DataManager as DM
from _1_dataloading.PT500DataManager import PT500DataStructure
from GenericDataStructures import RawSensorData

# Absolute root path
rootPath: str = os.path.join(Path(__file__).parent.parent, '_0_rawdata', 'PT500mini_C')


def readFile(path: str, fileName: str) -> PT500DataStructure:
    """
    Read data from a single mat file.

    :param path: secondary directory where the file is located
    :param fileName: file name
    :returns: an initialized PT500DataStructure object
    """
    pt500c = PT500DataStructure()
    pt500c.path = path + "/" + fileName
    pt500c.rpm = 2400

    faultB, faultG = 0, 0
    if 'bb' in fileName:
        faultB = 1
    elif 'bi' in fileName:
        faultB = 2
    elif 'bo' in fileName:
        faultB = 3

    if 'gd' in fileName:
        faultG = 1
    elif 'gl' in fileName:
        faultG = 2
    elif 'gm' in fileName:
        faultG = 3

    pt500c.faultType = 4 * faultB + faultG

    mat: dict[str, numpy.ndarray] = scipy.io.loadmat(os.path.join(rootPath, path, fileName))

    for (key, value) in mat.items():
        if 'Data0' in key:
            pt500c.listData = value.reshape(-1)

    return pt500c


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


def genericSet(channel: int) -> List[PT500DataStructure]:
    """
    Read all readable data of a given rpm into memory.

    :param channel: Placement of the sensor, can be 3 or 4.
        3 represents location in the bearing, 4 represents location in the connection.
    :return: List of PT500DataStructure of all file
    """
    listData: List[PT500DataStructure] = []

    assert channel in [3, 4]
    folder = 'channel' + str(channel)
    fullPath: str = os.path.join(rootPath, folder)
    if os.path.isdir(fullPath):
        for name in os.listdir(fullPath):
            listData.append(readFile(folder, name))

    return listData


def labeledFault(channel: int, bFault: Union[str, List[str], None], gFault: Union[str, List[str], None])\
        -> List[PT500DataStructure]:
    """
    Read all data of the specified load of some fault type(s) into memory.
    For OR fault data, only those with fault position in 6 are accepted.

    :param channel: Placement of the sensor, can be 3 or 4.
        3 represents location in the bearing, 4 represents location in the connection.
    :param bFault: type of bearing fault, in ['b', 'i', 'o', 'n']. None for all.
    :param gFault: type of gear fault, in ['d', 'l', 'm', 'n']. None for all.
    :return: list of PT500DataStructure of all legal file.
    """
    listData: List[PT500DataStructure] = []

    if bFault is None:
        bFault = ['b', 'i', 'o', 'n']
    elif type(bFault) is str:
        assert bFault in ['b', 'i', 'o', 'n']
        bFault = [bFault]

    if gFault is None:
        gFault = ['d', 'l', 'm', 'n']
    elif type(gFault) is str:
        assert gFault in ['d', 'l', 'm', 'n']
        gFault = [gFault]

    assert channel in [3, 4]
    folder = 'channel' + str(channel)
    fullPath: str = os.path.join(rootPath, folder)
    if os.path.isdir(fullPath):
        for name in os.listdir(fullPath):
            if name[1] in bFault and name[4] in gFault:
                listData.append(readFile(folder, name))

    assert len(listData) > 0
    return listData


if __name__ == '__main__':
    # Read all data
    datas = labeledFault(3, 'n', None)
    for data in datas:
        data.printInfo()
        # serialize data
        raw = DM.serialize(data)
        # Print data length
        print(raw.data.shape)
