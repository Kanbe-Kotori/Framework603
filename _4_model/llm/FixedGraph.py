import os
import numpy
import _1_dataloading.WR603ADataManager as WR603


if __name__ == '__main__':
    for label in range(6):
        # adjMatrix = numpy.ones([984, 18, 18])
        # adjMatrix = numpy.array([numpy.eye(18)] * 984)
        adjMatrix = numpy.array([WR603.getAdjMatrix()] * 984)
        print(adjMatrix.shape)

        filePath = './fixed_output/prior3'
        if not os.path.exists(filePath):
            os.makedirs(filePath)
        fileName = filePath + '/train_{}.npy'.format(label)
        numpy.save(fileName, adjMatrix)

    for label in range(6):
        # adjMatrix = numpy.ones([421, 18, 18])
        # adjMatrix = numpy.array([numpy.eye(18)] * 421)
        adjMatrix = numpy.array([WR603.getAdjMatrix()] * 421)
        print(adjMatrix.shape)

        filePath = './fixed_output/prior3'
        if not os.path.exists(filePath):
            os.makedirs(filePath)
        fileName = filePath + '/test_{}.npy'.format(label)
        numpy.save(fileName, adjMatrix)

