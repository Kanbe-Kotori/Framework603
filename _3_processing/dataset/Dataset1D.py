import torch
import torch.utils.data as data
from numpy import ndarray
from GenericDataStructures import WindowedSensorData, DiffedSensorData
from typing import List, Tuple, Union


class Dataset1D(data.Dataset):
    def __init__(self):
        self.listData: list[tuple[torch.Tensor, int]] = []

    def __len__(self):
        return len(self.listData)

    def __getitem__(self, index):
        return self.listData[index]

    def getLoader(self, batchSize) -> data.DataLoader:
        """
        Construct the DataLoader of the dataset.

        :param batchSize: batch size
        :return: torch.utils.data.DataLoader object.
        """
        return data.DataLoader(
            dataset=self,
            batch_size=batchSize,
            shuffle=True
        )

    def count(self):
        """
        Calculate the number of each fault type.

        :return: result of pandas.value_counts()
        """
        import pandas as pd
        count = pd.value_counts([a[1] for a in self.listData])
        return count


def merge(dataset1: Dataset1D, dataset2: Dataset1D):
    newDataset = Dataset1D()
    newDataset.listData = dataset1.listData + dataset2.listData
    return newDataset


class SDHandler(Dataset1D):
    """
    Use sensor data to generate the dataset of 1d signal.
    """

    def __init__(self, listData: List[Union[WindowedSensorData, DiffedSensorData]]):
        """
        Constructor of the dataset.

        :param listData: output of MovingWindow.py
        """
        super().__init__()
        for sData in listData:
            for oneData in sData.data:
                self.listData.append((torch.tensor(oneData, dtype=torch.float), sData.label))


class NdarrayHandler(Dataset1D):
    """
    Use the data cut by moving window to generate the dataset of 1d signal.
    """

    def __init__(self, listData: List[Tuple[ndarray, int]]):
        """
        Constructor of the dataset.

        :param listData: output of MovingWindow.py
        """
        super().__init__()
        for array, label in listData:
            assert array.ndim == 2 or array.ndim == 3
            if array.ndim == 2:
                array = array.reshape([array.shape[0], 1, -1])
            for _ in range(array.shape[0]):
                self.listData.append((torch.tensor(array[_], dtype=torch.float), label))
