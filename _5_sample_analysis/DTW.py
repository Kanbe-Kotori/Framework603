import numpy
from numpy import ndarray
from fastdtw import fastdtw

euclidean = lambda a, b: (a - b) ** 2
manhattan = lambda a, b: abs(a - b)


def compute(sample1: ndarray, sample2: ndarray):
    if sample1.ndim == 2:
        sample1 = sample1[:, numpy.newaxis, :]
    if sample2.ndim == 2:
        sample2 = sample2[:, numpy.newaxis, :]
    assert sample1.shape == sample2.shape

    distances = []
    N, B, L = sample1.shape
    for i in range(N):
        singleDistance = 0.0
        for channel in range(B):
            seriesA = sample1[i, channel, :]
            seriesB = sample2[i, channel, :]
            distance, path = fastdtw(seriesA, seriesB, dist=euclidean)
            singleDistance += distance

        distances.append(singleDistance)

    return numpy.mean(distances)
