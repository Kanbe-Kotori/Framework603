import numpy

from GenericDataStructures import RawSensorData


def additiveGaussian(singleData: RawSensorData, snr, seed=None):
    """
    Adding Gaussian noise with a specified signal-to-noise ratio to data in a RawSensorData object.

    :param singleData: a RawSensorData object.
    :param snr: signal-to-noise ratio.
    :param seed: random seed. Default None for no seed.
    :return: noisy data.
    """
    if seed is not None:
        numpy.random.seed(seed)
    signalPower = numpy.mean(numpy.abs(singleData.data) ** 2)
    noisePower = signalPower * (10 ** (-snr / 10))
    noise = numpy.random.normal(0, numpy.sqrt(noisePower), singleData.getLength())
    singleData.data = singleData.data + noise
    return singleData


if __name__ == '__main__':
    import _1_dataloading.CWRUDataManager as DataManager
    import _2_preprocessing.MovingWindow as MovingWindow
    import _7_visualization.WaveformVisualization as Wave

    # Sequence: adding noise -> moving window
    fullData = DataManager.serializeDE(DataManager.labeledFault(0, 7, '12k')[0])
    cleanData = MovingWindow.fixedNumber(fullData, 512, 10, 0, 1)
    noisyData = additiveGaussian(fullData, 0)
    noisyData = MovingWindow.fixedNumber(noisyData, 512, 10, 0, 1)

    for i in range(10):
        Wave.singleSensor(cleanData.data[i], './resultNoise', str(i))
        Wave.singleSensor(noisyData.data[i], './resultNoise', str(i) + '-noise')

