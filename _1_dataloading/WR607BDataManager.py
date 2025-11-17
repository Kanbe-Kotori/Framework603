import copy
import os
import numpy
from numpy import ndarray
from pathlib import Path
from typing import Union, List, Dict, Tuple

from GenericDataStructures import RawSensorData

# Absolute root path
rootPath: str = os.path.join(Path(__file__).parent.parent, '_0_rawdata', 'WR607Beta2/processed')


class WR607BDataStructure:
    def __init__(self):
        # Sampling frequency, 100Hz for all samples
        self.frequency: int = 100
        # Fault type, which can be 1 for Flange loosening, 2 for Roller missing,
        # and 3 for Motor gear wear, 4 for Spring degradation, and 5 for Suspension loosening.
        self.faultType: int = -1
        # Dict of vibration signal data.
        self.dictData: Dict[str, ndarray] = dict()
        # Type of sensors. 'v*' for wheel velocity, 'u*' for voltage, 'i*' for current,
        # 'a*' for acceleration, and 'w*' for angular velocity.
        self.sensors: List[str] = ['v1', 'v2', 'v3', 'u1', 'u2', 'u3', 'i1', 'i2', 'i3', 'wx', 'wy', 'wz', 'ax', 'ay', 'az']

    def printInfo(self):
        """
        Print some basic information of this object
        """
        print(
            'fault type: {},'.format(self.faultType),
            'sensor numbers: {},'.format(len(self.dictData)),
            'data length (v1): {}'.format(len(self.dictData['v1']))
        )


def readFile(fileName: str) -> WR607BDataStructure:
    """
    Read data from a single npz file.

    :param fileName: file name
    :returns: an initialized WR603DataStructure object
    """
    robot603data = WR607BDataStructure()

    if 'songdong' in fileName:
        if 'left' in fileName:
            robot603data.faultType = 2
        else:
            robot603data.faultType = 3
    elif 'mosun' in fileName or 'queshi' in fileName:
        robot603data.faultType = 1
    elif 'normal' in fileName:
        robot603data.faultType = 0
    else:
        robot603data.faultType = -1
        print('Unresolvable name: ' + fileName)

    fullPath = os.path.join(rootPath, fileName)
    fullData = numpy.load(fullPath)
    # if fullData.keys().__contains__('information'):
    #     print(fullData['information'])
    for i in range(15):
        robot603data.dictData[robot603data.sensors[i]] = fullData[:, i]

    return robot603data


def readAll() -> List[WR607BDataStructure]:
    """
    Read all readable data into memory.
    This means that all sensor data for all faults will be used.

    :return: List of WR603DataStructure of all file
    """
    listData: List[WR607BDataStructure] = []
    for name in os.listdir(rootPath):
        listData.append(readFile(name))
    return listData


def labeledFault(labelType: Union[int, List[int]]) -> List[WR607BDataStructure]:
    """
    Read all data with one certain type of fault into memory.

    :param labelType: type of fault, 0-5 (0 for baseline), both single int and list accepted.
    :return: list of WR603DataStructure
    """
    if type(labelType) is int:
        labelType = [labelType]
    return [x for x in readAll() if x.faultType in labelType]


def simulateIMUFault(newLabel: int, faultType: str, param: float,
                     base: WR607BDataStructure = labeledFault(0)[0],
                     affectedSensors: List[str] = ['wx', 'wy', 'wz', 'ax', 'ay', 'az']) -> WR607BDataStructure:
    faulty = copy.deepcopy(base)
    faulty.faultType = newLabel

    for sensor in affectedSensors:
        if sensor not in faulty.dictData:
            print(f"[simulateIMUFault] Warning: Sensor {sensor} not found in data.")
            continue

        x = faulty.dictData[sensor]
        n = len(x)
        t = numpy.arange(n)

        mean, std = numpy.mean(x), numpy.std(x)
        amplitude = numpy.max(numpy.abs(x - mean)) + 1e-8

        if faultType == 'drift':
            drift = param * amplitude * (t / n)
            x_fault = x + drift
        elif faultType == 'noise':
            rng = numpy.random.default_rng(19260817)
            noise = rng.normal(0, param * std, size=n)
            x_fault = x + noise
        elif faultType == 'gain':
            x_fault = (1 + param) * x
        else:
            print(f"[simulateIMUFault] Unknown fault type: {faultType}")
            x_fault = x

        faulty.dictData[sensor] = x_fault

    return faulty


def serialize(wr: WR607BDataStructure, unusedSensor: Union[str, List[str], None] = None) -> RawSensorData:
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
    # Read all data
    # datas = readAll()
    # for data in datas:
    #     data.printInfo()
    #     raw = serialize(data)
    #     # Print rest number of sensors
    #     print(raw.numChannel)

    # Render wave imgs
    import _7_visualization.WaveformVisualization as W
    import _2_preprocessing.Normalization as N

    # data = serialize(labeledFault(1)[0])
    # data = N.rangeNormAuto(data, rangeMin=-1, rangeMax=1)
    # colors = ['orange'] * 3 + ['r'] * 3 + ['g'] * 3 + ['c'] * 3
    # for pos in numpy.arange(0, 24000, 4000):
    #     for ch in range(12):
    #         slicedData = data.data[ch, pos:pos + 4001]
    #         minVal = numpy.min(slicedData, keepdims=True)
    #         maxVal = numpy.max(slicedData, keepdims=True)
    #         slicedData = 2 * (slicedData - minVal) / (maxVal - minVal + 1e-8) - 1
    #
    #         W.singleSensor(slicedData, './vis_607a/{}'.format(pos), str(ch), colors[ch], False)

    datas = [serialize(data, unusedSensor=[]) for data in readAll()]
    datas = N.zNormAll(datas)
    # datas, rangeMin, rangeMax = N.rangeNormAll(datas, -1, 1)
    for data in datas:
        for pos in numpy.arange(0, 24000, 4000):
            slicedData = data.data[:, pos:pos + 4001]
            W.multiSensor(slicedData, './vis_607b/{}'.format(data.label), str(pos),
                          sensorNames=['v1', 'v2', 'v3', 'u1', 'u2', 'u3', 'i1', 'i2', 'i3', 'wx', 'wy', 'wz', 'ax', 'ay', 'az'],
                          tickRange=500)
