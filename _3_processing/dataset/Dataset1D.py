import os.path
import pickle
import random
import torch
import torch.utils.data as data
from numpy import ndarray
from GenericDataStructures import WindowedSensorData, DiffedSensorData
from typing import List, Tuple, Union, Dict


class Dataset1D(data.Dataset):
    def __init__(self):
        self.listData: List[Tuple[torch.Tensor, int]] = []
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

    def getDataByClass(self) -> Dict[int, torch.Tensor]:
        dataDict = {}

        for feature, label in self.listData:
            if label not in dataDict:
                dataDict[label] = []
            dataDict[label].append(feature)

        for label in dataDict:
            dataDict[label] = torch.stack(dataDict[label], dim=0)

        return dataDict


def merge(dataset1: Dataset1D, dataset2: Dataset1D) -> Dataset1D:
    """
    Merge two datasets into one.

    :param dataset1: dataset 1.
    :param dataset2: dataset 2.
    :return: merged dataset.
    """
    newDataset = Dataset1D()
    newDataset.listData = dataset1.listData + dataset2.listData
    return newDataset


def split(dataset: Dataset1D, ratio: float, seed=None) -> Tuple[Dataset1D, Dataset1D]:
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
    dataset1 = Dataset1D()
    dataset2 = Dataset1D()
    shuffledData = dataset.listData.copy()
    random.shuffle(shuffledData)
    index = int(len(shuffledData) * ratio)
    dataset1.listData = shuffledData[:index]
    dataset2.listData = shuffledData[index:]
    return dataset1, dataset2


def save(dataset: Dataset1D, filePath: str, fileName: str) -> None:
    if not os.path.exists(filePath):
        os.makedirs(filePath)
    fullPath = os.path.join(filePath, fileName)
    with open(fullPath, 'wb') as f:
        pickle.dump(dataset.listData, f)
        f.close()


def load(fullPath: str) -> Dataset1D:
    dataset = Dataset1D()
    with open(fullPath, 'rb') as f:
        dataset.listData = pickle.load(f)
        f.close()
    return dataset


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


class NDArrayHandler(Dataset1D):
    """
    Use the data cut by moving window to generate the dataset of 1d signal.
    """

    def __init__(self, listData: List[Tuple[ndarray, int]], multiSampleInArray=True):
        """
        Constructor of the dataset.

        :param listData: output of MovingWindow.py
        """
        super().__init__()
        for array, label in listData:
            flag = 0 if multiSampleInArray else 1
            assert array.ndim + flag in [2, 3]

            if multiSampleInArray:
                if array.ndim == 2:
                    array = array.reshape([array.shape[0], 1, -1])
                for _ in range(array.shape[0]):
                    self.listData.append((torch.tensor(array[_], dtype=torch.float), label))
            else:
                self.listData.append((torch.tensor(array, dtype=torch.float), int(label)))


class NDArrayHandler2(Dataset1D):
    """
    Generate a  Dataset from two NDArrays (x, y) of equal length.
    Each example is (x[i], y[i]).
    """

    def __init__(self, x: ndarray, y: ndarray):
        """
        :param x: feature array, typically of shape [N, ...]
        :param y: label array, shape [N, ...], same length as x
        """
        super().__init__()
        assert isinstance(x, ndarray) and isinstance(y, ndarray)
        assert len(x) == len(y)
        assert x.ndim == 2 or x.ndim == 3

        for i in range(len(x)):
            tensor_x = torch.tensor(x[i], dtype=torch.float)
            tensor_y = int(y[i]) if not isinstance(y[i], (list, tuple, ndarray)) else torch.tensor(y[i])
            self.listData.append((tensor_x, tensor_y))


class TensorHandler(Dataset1D):
    """
    Use tensor-based moving-window data to generate dataset for 1D signal.
    """

    def __init__(self, listData: List[Tuple[torch.Tensor, int]], multiSampleInArray=True):
        """
        :param listData: list of (tensor, label), where tensor is already a PyTorch Tensor.
        :param multiSampleInArray: True if each tensor contains multiple samples.
        """
        super().__init__()

        for tensor, label in listData:
            flag = 0 if multiSampleInArray else 1
            assert tensor.ndim + flag in [2, 3, 4], f"{tensor.ndim} {tensor.shape}"  # 4 -> DiffedData

            if multiSampleInArray:
                if tensor.ndim == 2:
                    tensor = tensor.reshape(tensor.shape[0], 1, -1)
                for i in range(tensor.shape[0]):
                    self.listData.append((tensor[i].float(), int(label)))
            else:
                self.listData.append((tensor.float(), int(label)))
