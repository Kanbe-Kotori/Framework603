from numpy import ndarray
from typing import List


class RawSensorData:
    def __init__(self, data: ndarray, label: int):
        assert data.ndim <= 2
        self.label: int = label
        if data.ndim == 1:
            self.data: ndarray = data.reshape([1, -1])
            self.numChannel: int = 1
        else:
            self.data: ndarray = data
            self.numChannel: int = data.shape[0]

    def multiChannel(self) -> bool:
        return self.numChannel > 1

    def getLength(self) -> int:
        return self.data.shape[1]


class WindowedSensorData:
    def __init__(self, data: List[ndarray], label: int):
        assert len(data) > 0
        assert all(arr.ndim == 2 for arr in data)
        self.numChannel: int = data[0].shape[0]
        self.numLength: int = data[0].shape[1]
        for item in data:
            assert item.shape[0] == self.numChannel
            assert item.shape[1] == self.numLength

        self.data: List[ndarray] = data
        self.label: int = label

    def __len__(self):
        return len(self.data)

    def __add__(self, other):
        assert type(other) is WindowedSensorData
        assert other.label == self.label
        assert other.numChannel == self.numChannel
        assert other.numLength == self.numLength
        wsd = WindowedSensorData(self.data+other.data, self.label)
        return wsd


class DiffedSensorData:
    def __init__(self, data: List[ndarray], label: int):
        assert len(data) > 0
        assert all(arr.ndim == 3 for arr in data)
        self.numNode: int = data[0].shape[0]
        self.numLength: int = data[0].shape[1]
        self.numDiff: int = data[0].shape[2]
        for item in data:
            assert item.shape[0] == self.numNode
            assert item.shape[1] == self.numLength
            assert item.shape[2] == self.numDiff

        self.data: List[ndarray] = data
        self.label: int = label

    def __len__(self):
        return len(self.data)
