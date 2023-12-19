import numpy
from numpy import ndarray


def degreeNorm(adjMatrix: ndarray) -> ndarray:
    assert len(adjMatrix.shape) == 2
    assert adjMatrix.shape[0] == adjMatrix.shape[1]

    degrees = numpy.sum(adjMatrix, axis=1)
    degreeMatrix = numpy.diag(degrees)
    normalized_adj_matrix = numpy.linalg.inv(degreeMatrix) @ adjMatrix
    return normalized_adj_matrix
