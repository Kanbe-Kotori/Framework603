import numpy
import torch
from numpy import ndarray
from torch import tensor
import networkx as nx


def genRandomGraph(numNode, prob):
    graph = nx.erdos_renyi_graph(numNode, prob)
    return nx.to_numpy_array(graph)


def degreeNorm(adjMatrix: ndarray) -> ndarray:
    """
    Left normalization.
    :param adjMatrix: the adjacency matrix
    :return: normalized matrix
    """
    assert len(adjMatrix.shape) == 2
    assert adjMatrix.shape[0] == adjMatrix.shape[1]

    degrees = numpy.sum(adjMatrix, axis=1)
    degreeMatrix = numpy.diag(degrees)
    normalized_adj_matrix = numpy.linalg.inv(degreeMatrix) @ adjMatrix
    return normalized_adj_matrix


def degreeNorm2(adjMatrix: ndarray) -> ndarray:
    """
    Common degree normalization.
    :param adjMatrix: the adjacency matrix
    :return: normalized matrix
    """
    assert len(adjMatrix.shape) == 2
    assert adjMatrix.shape[0] == adjMatrix.shape[1]

    degrees = numpy.sum(adjMatrix, axis=1)
    degreeMatrix = numpy.diag(degrees)
    degreeMatrixInvSqrt = numpy.linalg.inv(numpy.sqrt(degreeMatrix))
    normalized_adj_matrix = degreeMatrixInvSqrt @ adjMatrix @ degreeMatrixInvSqrt
    return normalized_adj_matrix


def degreeNormAll(adjMatrix: ndarray) -> ndarray:
    """
    Left normalization.
    :param adjMatrix: the adjacency matrix
    :return: normalized matrix
    """
    assert len(adjMatrix.shape) == 3
    assert adjMatrix.shape[1] == adjMatrix.shape[2]

    degrees = numpy.sum(adjMatrix, axis=-1)  # Shape: [B, N]
    degrees[degrees == 0] = 1

    invDegreeMatrix = numpy.expand_dims(1.0 / degrees, axis=-1)  # Shape: [B, N, 1]
    normalized_adj_batch = invDegreeMatrix * adjMatrix  # Broadcast multiplication (element-wise)

    return normalized_adj_batch


def matrixToIndex(adjMatrix: ndarray, weight=False):
    row, col = numpy.nonzero(adjMatrix)
    edge_index = numpy.vstack((row, col))
    edge_weight = adjMatrix[row, col]
    if weight:
        return edge_index, edge_weight
    else:
        return edge_index


def tensorToIndex(adjMatrix: tensor, weight=False):
    edge_index = adjMatrix.nonzero(as_tuple=False).t()
    edge_weight = adjMatrix[edge_index[0], edge_index[1]]
    if weight:
        return edge_index, edge_weight
    else:
        return edge_index


def tensorToIndices(matrix: tensor, weight=False):
    B, N, _ = matrix.shape
    edges = []
    values = []
    for bi in range(B):
        adj_i = matrix[bi]
        row, col = torch.nonzero(adj_i, as_tuple=True)
        value = adj_i[row, col]

        offset = bi * N
        row += offset
        col += offset

        edge_idx = torch.stack([row, col], dim=0)
        edges.append(edge_idx)
        values.append(value)

    edges = torch.cat(edges, dim=1)
    values = torch.cat(values, dim=0)

    if weight:
        return edges, values
    else:
        return edges
