import copy

import numpy
from numpy import ndarray
import scipy.fftpack as fft

from GenericDataStructures import WindowedSensorData


def transform(singleData: ndarray) -> ndarray:
    """
    Perform Fourier transform on ONE signal, then do numpy.abs() on the result.
    This method will not alter the values of input data.

    :param singleData: ONE signal data cut by MovingWindow.py in module 2.
    :return: absolute value of the result of Fourier transform.
    """
    assert singleData.ndim == 2 and singleData.shape[0] == 1
    singleData = singleData.squeeze()
    length = singleData.shape[0]
    tLength: int = int(numpy.power(2, numpy.ceil(numpy.log2(length))))
    fftResult = fft.fft(x=singleData, n=tLength)
    positiveHalf = numpy.abs(fftResult[:tLength//2]) * 2 / tLength
    return positiveHalf


def transformAll(wData: WindowedSensorData) -> WindowedSensorData:
    """
    Perform Fourier transform on each signal from a WindowedSensorData object.
    This method will alter the values of input data.

    :param wData: a WindowedSensorData object.
    :return: processed wData.
    """
    wData.data = [transform(singleData) for singleData in wData.data]
    return wData


if __name__ == '__main__':
    import _1_dataloading.CWRUDataManager as CWRU
    import _2_preprocessing.MovingWindow as MW
    import _3_processing.FFTWindowFunctions as WF
    import _7_visualization.WaveformVisualization as Wave

    data = CWRU.serializeDE(CWRU.labeledFault(1, 7, '12k')[0])
    data = MW.one(data, 512, 0.2)
    # Note: WF will alter original data, so deepcopy is necessary.
    hamming = WF.HammingWindow(copy.deepcopy(data))
    blackman = WF.BlackmanWindow(copy.deepcopy(data))
    flapTop = WF.flapTopWindow(copy.deepcopy(data))

    Wave.singleSensor(data.data[0], './FFT', 'raw')
    Wave.singleSensor(transform(data.data[0]), './FFT', 'raw fft')
    Wave.singleSensor(transform(hamming.data[0]), './FFT', 'hamming')
    Wave.singleSensor(transform(blackman.data[0]), './FFT', 'blackman')
    Wave.singleSensor(transform(flapTop.data[0]), './FFT', 'flapTop')
