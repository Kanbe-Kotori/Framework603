import numpy
from numpy import ndarray
from GenericDataStructures import WindowedSensorData


def HammingWindow(wData: WindowedSensorData, alpha: float = 25 / 46) -> WindowedSensorData:
    """
    Multiply each small segments from WindowedSensorData with a Hamming window.
    This method will alter the values of input data.

    :param wData: a WindowedSensorData object.
    :param alpha: parameter of Hamming window, default 25/46 = 0.5435……
        At this time, the first side lobe is cancelled.
        Alpha can also be set to 0.5, in which case this method is called a Hann window.
    :return: processed wData.
    """
    length = wData.numLength
    hamming: ndarray = alpha - (1 - alpha) * numpy.cos(2 * numpy.pi * numpy.arange(length) / (length - 1))
    for singleData in wData.data:
        singleData *= hamming
    return wData


def BlackmanWindow(wData: WindowedSensorData, alpha: float = 0.16) -> WindowedSensorData:
    """
    Multiply each small segments from WindowedSensorData with a Blackman window.
    This method will alter the values of input data.

    :param wData: a WindowedSensorData object.
    :param alpha: parameter of Blackman window, default 0.16
    :return: processed wData.
    """
    length = wData.numLength
    alpha_0 = (1 - alpha) / 2  # 3969/9304 for exact Blackman
    alpha_1 = 0.5  # 1155/2326 for exact Blackman
    alpha_2 = alpha / 2  # 715/9304 for exact Blackman
    n = numpy.arange(length)
    blackman: ndarray = (alpha_0 -
                         alpha_1 * numpy.cos(2 * numpy.pi * n / (length - 1)) +
                         alpha_2 * numpy.cos(4 * numpy.pi * n / (length - 1)))

    for singleData in wData.data:
        singleData *= blackman
    return wData


def flapTopWindow(wData: WindowedSensorData) -> WindowedSensorData:
    """
    Multiply each small segments from WindowedSensorData with a flap top window.
    This method will alter the values of input data.
    Parameters are copied from https://www.mathworks.com/help/signal/ref/flattopwin.html.

    :param wData: a WindowedSensorData object.
    :return: processed wData.
    """
    length = wData.numLength
    alpha_0 = 0.21557895
    alpha_1 = 0.41663158
    alpha_2 = 0.277263158
    alpha_3 = 0.083578947
    alpha_4 = 0.006947368
    n = numpy.arange(length)
    flapTop: ndarray = (alpha_0 -
                        alpha_1 * numpy.cos(2 * numpy.pi * n / (length - 1)) +
                        alpha_2 * numpy.cos(4 * numpy.pi * n / (length - 1)) -
                        alpha_3 * numpy.cos(6 * numpy.pi * n / (length - 1)) +
                        alpha_4 * numpy.cos(8 * numpy.pi * n / (length - 1)))
    for singleData in wData.data:
        singleData *= flapTop
    return wData


def KaiserWindow():
    """
    TODO
     :return: nil
    """
    pass
