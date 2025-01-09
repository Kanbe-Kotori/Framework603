import numpy
from numpy import ndarray


def pearson(data: ndarray) -> ndarray:
    assert data.ndim == 2

    data_transposed = data.T
    matrix = numpy.corrcoef(data_transposed, rowvar=False)
    return matrix
