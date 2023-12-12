import os
import numpy
from numpy import ndarray
import matplotlib.pyplot as plt
import pywt


def transformAndSaveContour(singleData: ndarray, filePath: str, fileName: str, imgLen: int = 64, cmap=plt.cm.gray,
                            wType: str = 'cgau8', sampleRate: int = 256, dataFreq: int = 12000):
    """
    Perform wavelet transform on ONE signal, and then save the result into specified path with specified name.
    The generated image will be a square plt.contourf image.

    :param singleData: ONE signal data cut by MovingWindow.py in module 2.
    :param filePath: output path of generated image
    :param fileName: file name of generated image
    :param imgLen: side length of the generated image
    :param cmap: color sequence of the generated image, default gray.
        See https://matplotlib.org/2.0.2/examples/color/colormaps_reference.html
    :param wType: type of wavelet used, default cgau8. See pywt.families().
        Also see https://de.mathworks.com/help/wavelet/ug/wavelet-families-additional-discussion.html
    :param sampleRate: sample rate, default 256. Higher values are more accurate but slower.
    :param dataFreq: frequency of input data. For example, 12000 or 48000 for CWRU.
        This value only affects ticks, and does not affect the output image.
    :return: nil
    """
    singleData = singleData.squeeze()
    assert singleData.ndim == 1

    # central frequency of wavelet
    cf = pywt.central_frequency(wType)

    # Assume that the scale is sc, and the sampling frequency is fs, then the actual frequency
    # fa = pywt.scale2frequency(wavelet, sc) * fs
    #    = cf * fs / sc
    # See pywt.scale2frequency().
    # To make fa ∈ (0, fs / 2], sc should be within [2 * cf, inf)

    # Actual frequency is an equidistant sequence of sampleRate points in total, with values from 0 to dataFreq / 2
    fa = dataFreq / 2 * (numpy.arange(1, sampleRate, 1) / sampleRate)
    # Bring in the formula above
    sc = cf * dataFreq / fa

    # coefs is a complex array
    coefs, frequencies = pywt.cwt(singleData, sc, wType, 1 / dataFreq)

    fig = plt.figure(constrained_layout=True)
    # disable the white edge around the picture
    fig.set_constrained_layout_pads(w_pad=0, h_pad=0)
    # picture side length = size in inch * dpi
    fig.set_size_inches(1, 1, forward=True)
    plt.tight_layout(pad=0)

    t = numpy.arange(0, len(singleData) * dataFreq, dataFreq)
    # disable the axis
    plt.axis('off')
    plt.contourf(t, frequencies, abs(coefs), cmap=cmap)

    if not os.path.isdir(filePath):
        os.makedirs(filePath)
    fullName = os.path.join(filePath, fileName)
    plt.savefig(fullName, dpi=imgLen)
    plt.close()


if __name__ == '__main__':
    import _1_dataloading.CWRUDataManager as CWRU
    import _2_preprocessing.MovingWindow as MW

    # Get data and cut
    fullData = [CWRU.serializeDE(data) for data in CWRU.general12kSet(load=1)]
    windowedSamples = [MW.fixedNumber(data, 512, 400) for data in fullData]

    # Counter for print progress
    finishedCounter = 0
    nameIndexCounter = [0] * 10

    # Generate images
    for sensorData in windowedSamples:
        label = sensorData.label
        path = os.path.join('./CWT_CWRU', str(label))
        for data in sensorData.data:
            transformAndSaveContour(data, path, str(nameIndexCounter[label]))
            nameIndexCounter[label] += 1
            finishedCounter += 1
            if finishedCounter % 10 == 0:
                print(str(nameIndexCounter) + " images generated.")

