import numpy
from numpy import ndarray
from typing import Tuple, List

from GenericDataStructures import RawSensorData


def zNorm(sensorData: RawSensorData) -> RawSensorData:
    """
    Perform z-normalization on each channel of a RawSensorData object.
    This method will alter the values of the object.

    :param sensorData: a RawSensorData object.
    :return: transformed data.
    """
    arr = sensorData.data
    sensorData.data = (arr - numpy.mean(arr, axis=1, keepdims=True)) / numpy.std(arr, axis=1, keepdims=True)
    return sensorData


def zNormAll(sensorDataList: List[RawSensorData]) -> List[RawSensorData]:
    all_data = numpy.concatenate([sd.data for sd in sensorDataList], axis=1)

    mean = numpy.mean(all_data, axis=1, keepdims=True)
    std = numpy.std(all_data, axis=1, keepdims=True)

    std[std == 0] = 1.0

    for sd in sensorDataList:
        sd.data = (sd.data - mean) / std

    return sensorDataList


def rangeNorm(sensorData: RawSensorData, dataMin: ndarray, dataMax: ndarray,
              rangeMin: float = 0, rangeMax: float = 1) -> RawSensorData:
    sensorData.data = rangeMin + (sensorData.data - dataMin) * (rangeMax - rangeMin) / (dataMax - dataMin)
    sensorData.data = numpy.clip(sensorData.data, a_min=rangeMin, a_max=rangeMax)
    return sensorData


def rangeNormAuto(sensorData: RawSensorData, rangeMin: float = 0, rangeMax: float = 1) -> RawSensorData:
    """
    Perform range normalization on each channel of a RawSensorData object.
    This method will alter the values of the object.

    :param sensorData: a RawSensorData object.
    :param rangeMin: min value.
    :param rangeMax: max value.
    :return: transformed data.
    """
    arr = sensorData.data
    arrMin = numpy.min(arr, axis=1, keepdims=True)
    arrMax = numpy.max(arr, axis=1, keepdims=True)
    sensorData.data = rangeMin + (arr - arrMin) * (rangeMax - rangeMin) / (arrMax - arrMin)
    return sensorData


def rangeNormAll(sensorDatas: List[RawSensorData], rangeMin: float = 0, rangeMax: float = 1) \
        -> Tuple[List[RawSensorData], ndarray, ndarray]:
    """
    Perform range normalization on each channel of a RawSensorData object.
    This method will alter the values of the object.

    :param sensorDatas: a list of RawSensorData objects.
    :param rangeMin: min value.
    :param rangeMax: max value.
    :return: transformed data.
    """
    assert len(sensorDatas) > 0

    arrMin = numpy.zeros([sensorDatas[0].numChannel, 1]) + numpy.inf
    arrMax = numpy.zeros([sensorDatas[0].numChannel, 1]) - numpy.inf

    for s in sensorDatas:
        sMax = numpy.max(s.data, axis=1, keepdims=True)
        sMin = numpy.min(s.data, axis=1, keepdims=True)
        arrMax = numpy.maximum(arrMax, sMax)
        arrMin = numpy.minimum(arrMin, sMin)

    for s in sensorDatas:
        s.data = (s.data - arrMin) * (rangeMax - rangeMin) / (arrMax - arrMin) + rangeMin

    return sensorDatas, arrMin, arrMax


def scaleNorm(sensorData: RawSensorData, scale: ndarray) -> RawSensorData:
    """
    Perform scale normalization on each channel of a RawSensorData object. Then, data will be clipped to [-1, 1].
    This method is used for testing set, and will alter the values of the object.

    :param sensorData: a RawSensorData object.
    :param scale: the scale that data to be divided.
    :return: transformed data.
    """
    assert numpy.all(scale > 0)
    arr = sensorData.data
    arr = arr / scale
    sensorData.data = numpy.clip(arr, -1, 1)
    return sensorData


def scaleNormAuto(sensorData: RawSensorData) -> Tuple[RawSensorData, ndarray]:
    """
    Perform automized scale normalization on each channel of a RawSensorData object.
    This method will alter the values of the object.

    :param sensorData: a RawSensorData object.
    :return: transformed data and calculated scale.
    """
    scale = numpy.max(numpy.abs(sensorData.data), axis=1, keepdims=True)
    sensorData.data = sensorData.data / scale
    return sensorData, scale


def scaleNormAll(sensorDatas: List[RawSensorData]) -> Tuple[List[RawSensorData], ndarray]:
    """
    Perform automized scale normalization based on min&max values of a list of RawSensorData objects.
    Each channel will be normalized separately.
    This method will alter the values of the object.

    :param sensorDatas: a list of RawSensorData objects.
    :return: transformed data and calculated scale.
    """
    assert len(sensorDatas) > 0
    numChannel = sensorDatas[0].numChannel

    scale = numpy.zeros(numChannel)
    for channel in range(numChannel):
        maxAbsVal = max(numpy.max(numpy.abs(data.data[channel, :])) for data in sensorDatas)
        scale[channel] = maxAbsVal
        for data in sensorDatas:
            data.data[channel, :] /= maxAbsVal

    scale = scale.reshape([-1, 1])
    return sensorDatas, scale


if __name__ == '__main__':
    import _1_dataloading.WR2021DataManager as WR

    allData = [WR.serialize(ds) for ds in WR.readAll()]
    # Show how to do normalize
    normData = [zNorm(d) for d in allData]
    # Print the maximum data value after z normalization
    for n in normData:
        print(numpy.max(n.data, axis=1))
        print(numpy.min(n.data, axis=1))
