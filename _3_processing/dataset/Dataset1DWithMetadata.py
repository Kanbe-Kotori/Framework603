import random
import torch
import torch.utils.data as data
import _3_processing.dataset.Dataset1D as Dataset1D
from numpy import ndarray
from GenericDataStructures import WindowedSensorData, DiffedSensorData
from typing import List, Tuple, Union


class Dataset1DWithMetadata(data.Dataset):
    def __init__(self):
        self.listData: List[Tuple[torch.Tensor, int, torch.Tensor]] = []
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

    def count(self):
        """
        Calculate the number of each fault type.

        :return: result of pandas.value_counts()
        """
        import pandas as pd
        count = pd.value_counts([a[1] for a in self.listData])
        return count

    def getLabels(self):
        labels = [label for _, label in self.listData]
        return set(labels)


def merge(dataset1: Dataset1DWithMetadata, dataset2: Dataset1DWithMetadata) -> Dataset1DWithMetadata:
    """
    Merge two datasets into one.

    :param dataset1: dataset 1.
    :param dataset2: dataset 2.
    :return: merged dataset.
    """
    newDataset = Dataset1DWithMetadata()
    newDataset.listData = dataset1.listData + dataset2.listData
    return newDataset


def split(dataset: Dataset1DWithMetadata, ratio: float, seed=None) -> Tuple[Dataset1DWithMetadata, Dataset1DWithMetadata]:
    """
    Randomly split one dataset into two.
    Can only be used for NO-OVERLAP windowed data, otherwise information leakage will occur.

    :param dataset: dataset to be split.
    :param ratio: split ratio.
    :param seed: random seed.
    :return: two datasets with specified proportions.
    """
    if seed is not None:
        random.seed(seed)
    dataset1 = Dataset1DWithMetadata()
    dataset2 = Dataset1DWithMetadata()
    shuffledData = dataset.listData.copy()
    random.shuffle(shuffledData)
    index = int(len(shuffledData) * ratio)
    dataset1.listData = shuffledData[:index]
    dataset2.listData = shuffledData[index:]
    return dataset1, dataset2


class SDHandler(Dataset1DWithMetadata):
    """
    Use sensor data to generate the dataset of 1d signal.
    """

    def __init__(self, sensorData: Union[WindowedSensorData, DiffedSensorData], metaData: ndarray):
        """
        Constructor of the dataset with metadata.

        :param sensorData: output of MovingWindow.py
        :param metaData: metaData of the dataset
        """
        super().__init__()
        assert len(sensorData.data) == metaData.shape[0], \
            'The length of data ({}) must equal to the length of metadata ({})'.format(len(sensorData.data), metaData.shape[0])

        for index, oneData in enumerate(sensorData.data):
            self.listData.append((
                torch.tensor(oneData, dtype=torch.float),
                sensorData.label,
                torch.tensor(metaData[index], dtype=torch.float)
            ))


class Dataset1DHandler(Dataset1DWithMetadata):
    """
    Use sensor data to generate the dataset of 1d signal with metadata.
    """

    def __init__(self, dataset1d: Dataset1D.Dataset1D, metaData: ndarray):
        """
        Constructor of the dataset.

        :param dataset1d: Dataset1D without Metadata
        :param metaData: metaData of the dataset
        """
        super().__init__()
        assert len(dataset1d.listData) == metaData.shape[0]

        for index, dData in enumerate(dataset1d.listData):
            self.listData.append((
                dData[0],
                dData[1],
                torch.tensor(metaData[index], dtype=torch.float)
            ))
