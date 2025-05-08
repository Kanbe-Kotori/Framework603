import os
import numpy
from matplotlib import pyplot as plt

import _1_dataloading.WR603ADataManager as WR603A
import _2_preprocessing.Normalization as N
import _2_preprocessing.MovingWindow as MW
import _3_processing.Correlation as C


if __name__ == '__main__':

    fullData = [WR603A.serialize(data) for data in WR603A.readAll()]
    normalizedData, _ = N.scaleNormAll(fullData)

    trainSamples = [MW.noOverLap(nData, 128, 0, 0.7) for nData in normalizedData]
    testSamples = [MW.noOverLap(nData, 128, 0.7, 1) for nData in normalizedData]

    for samples in trainSamples:
        filePath = './pearson_output/0.6'
        if not os.path.exists(filePath):
            os.makedirs(filePath)
        fileName = filePath + '/train_{}.npy'.format(samples.label)

        threshold = 0.6
        results = []
        conns = 0
        for idx, data in enumerate(samples.data):
            pearson = C.pearson(data)
            pearson = numpy.abs(pearson)
            adjMatrix = numpy.where(pearson >= threshold, 1, 0)
            conns += adjMatrix.sum()
            results.append(adjMatrix)

        print('label {} threshold {} avg conns: {:.2f}'.format(samples.label, threshold, conns / len(samples.data)))
        results = numpy.array(results)
        numpy.save(fileName, results)
