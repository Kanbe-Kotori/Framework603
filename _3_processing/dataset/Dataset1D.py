import torch
import torch.utils.data as data
from GenericDataStructures import WindowedSensorData

from typing import List


class Dataset1D(data.Dataset):
    """
    Use the data cut by moving window to generate the dataset of 1d signal.
    """

    def __init__(self, listData: List[WindowedSensorData]):
        """
        Constructor of the dataset.

        :param listData: output of MovingWindow.py
        """
        self.listData: list[tuple[torch.Tensor, int]] = []
        for wData in listData:
            for oneData in wData.data:
                self.listData.append((torch.tensor(oneData, dtype=torch.float), wData.label))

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
