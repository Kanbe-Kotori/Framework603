import numpy
from numpy import ndarray
from GenericDataStructures import RawSensorData, WindowedSensorData
from typing import List


def fixedStep(sensorData: RawSensorData, windowSize: int, step: int, startRatio: float = 0, endRatio: float = 1) \
        -> WindowedSensorData:
    """
    Cut the long sequence into small segments with fixed overlap by moving window.
    Can be used for either upper or lower sampling according to the value of step.

    :param sensorData: raw sensor data.
    :param windowSize: size of moving window
    :param step: length of step.
    :param startRatio: start ratio of cut, default 0
    :param endRatio: end ratio of cut, default 1
    :return: windowed data.
    """
    listWindow: List[ndarray] = []
    current: int = int(sensorData.getLength() * startRatio)
    end: int = int(sensorData.getLength() * endRatio)
    while current + windowSize <= end:
        window = sensorData.data[:, current:current + windowSize]
        listWindow.append(window)
        current += step

    return WindowedSensorData(listWindow, sensorData.label)


def noOverLap(sensorData: RawSensorData, windowSize: int, startRatio: float = 0, endRatio: float = 1) \
        -> WindowedSensorData:
    """
    Cut the long sequence into small segments without overlap by moving window.

    :param sensorData: raw sensor data.
    :param windowSize: size of moving window
    :param startRatio: start ratio of cut, default 0
    :param endRatio: end ratio of cut, default 1
    :return: list of small cut segments
    """
    return fixedStep(sensorData, windowSize, windowSize, startRatio, endRatio)


def fixedNumber(sensorData: RawSensorData, windowSize: int, number: int, startRatio: float = 0, endRatio: float = 1) \
        -> WindowedSensorData:
    """
    Cut the long sequence into small segments with fixed total number by moving window.

    :param sensorData: raw sensor data.
    :param windowSize: size of moving window
    :param number: number of total segments per sequences
    :param startRatio: start ratio of cut, default 0
    :param endRatio: end ratio of cut, default 1
    :return: list of small cut segments
    """
    listWindow: List[ndarray] = []
    current: int = int(sensorData.getLength() * startRatio)
    step: int = int((sensorData.getLength() * (endRatio - startRatio) - windowSize) / (number - 1))
    for _ in range(number):
        window = sensorData.data[:, current:current + windowSize]
        listWindow.append(window)
        current += step

    return WindowedSensorData(listWindow, sensorData.label)


def one(sensorData: RawSensorData, windowSize: int, startRatio: float = 0) -> WindowedSensorData:
    """
    Get only ONE segment from each long sequence by moving window.

    :param sensorData: raw sensor data.
    :param windowSize: size of moving window
    :param startRatio: start ratio of cut, default 0
    :return: list of small cut segments
    """
    current: int = int(sensorData.getLength() * startRatio)
    window: ndarray = sensorData.data[:, current:current + windowSize]

    return WindowedSensorData([window], sensorData.label)


if __name__ == '__main__':
    import _1_dataloading.WR2021DataManager as WR
    import _2_preprocessing.Normalization as N
    import _7_visualization.WaveformVisualization as Wave

    fullData = [WR.serialize(data, unusedSensor=['E1', 'E2', 'E3', 'E4']) for data in WR.readAll()]
    nData, _ = N.scaleNormAll(fullData)
    # Show how to slide windows on data
    wData = [fixedNumber(data, 128, 5) for data in nData]
    # Show some results
    for w in wData:
        for i, singleWave in enumerate(w.data):
            Wave.multiSensor(singleWave, './result', '{}_{}'.format(w.label, i), tickDivisor=100, tickRange=1)
