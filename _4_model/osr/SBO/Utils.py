import os
import pickle
import random
import numpy
from numpy import ndarray
import torch
import torch.utils.data as data


class AugmentedDataset(data.Dataset):
    def __init__(self):
        self.listData: list[tuple[torch.Tensor, torch.Tensor, torch.Tensor, int]] = []
        self.shuffled: bool = False

    def __len__(self):
        return len(self.listData)

    def __getitem__(self, index):
        return self.listData[index]

    def getLoader(self, batchSize, shuffle=None) -> data.DataLoader:
        """
        Construct the DataLoader of the dataset.

        :param batchSize: batch size
        :param shuffle: whether shuffle the dataset.
        :return: torch.utils.data.DataLoader object.
        """
        if shuffle is None:
            return data.DataLoader(
                dataset=self,
                batch_size=batchSize,
                shuffle=True
            )

        if not self.shuffled:
            random.seed(shuffle)
            random.shuffle(self.listData)
            self.shuffled = True
        return data.DataLoader(
            dataset=self,
            batch_size=batchSize,
            shuffle=False
        )

    def save(self, filePath: str, fileName: str) -> None:
        if not os.path.exists(filePath):
            os.makedirs(filePath)
        fullPath = os.path.join(filePath, fileName)
        with open(fullPath, 'wb') as f:
            pickle.dump(self.listData, f)
            f.close()

    @staticmethod
    def load(fullPath: str):
        dataset = AugmentedDataset()
        with open(fullPath, 'rb') as f:
            dataset.listData = pickle.load(f)
            f.close()
        return dataset


def gamma(dimensions, mu=1.0, sigma=1.0):
    s = numpy.random.normal(0, 1, dimensions)
    s = s / numpy.linalg.norm(s)
    n = numpy.random.normal(0, 1, dimensions)
    n = n / numpy.sqrt(dimensions)
    return mu * s + sigma * n


def softBoundary(dMin, dLikely, sigma=0.5, kappa=7):
    exp = (dMin + dLikely) / (sigma * dLikely * kappa)
    likelihood = 1 / (1 + numpy.exp(exp))
    return likelihood


def genSBOSample(listSample: ndarray, srcSample: ndarray, dLikely, dOffset):
    SBOSample = srcSample.copy()
    while True:
        SBOSample += dOffset * gamma(listSample.shape[1], 1, 1)
        distances = numpy.linalg.norm(listSample - SBOSample, axis=1)
        dMin = numpy.min(distances)
        if dMin > dLikely or numpy.random.uniform(0, 1) > softBoundary(dMin, dLikely):
            break

    return SBOSample

