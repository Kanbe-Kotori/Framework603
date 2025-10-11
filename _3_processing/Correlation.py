import numpy
from numpy import ndarray
from sklearn.feature_selection import mutual_info_regression


def pearson(data: ndarray) -> ndarray:
    assert data.ndim == 2

    data_transposed = data.T
    matrix = numpy.corrcoef(data_transposed, rowvar=False)
    return matrix


def mi(data: ndarray, n_neighbors: int = 5) -> ndarray:
    assert data.ndim == 2
    n_samples, n_features = data.shape
    matrix = numpy.zeros((n_features, n_features))

    for i in range(n_features):
        for j in range(i+1, n_features):
            mi_val = mutual_info_regression(
                data[:, i].reshape(-1, 1),
                data[:, j],
                n_neighbors=n_neighbors,
                random_state=42
            )[0]
            matrix[i, j] = mi_val
            matrix[j, i] = mi_val

    return matrix
