import os.path
import random
import torch
import torch.utils.data as data
import torchvision
import PIL.Image as Image

from typing import List, Tuple, Union
from abc import ABC

CommonTransform = torchvision.transforms.Compose([
    torchvision.transforms.ToTensor(),
    # torchvision.transforms.Normalize(mean=0.5, std=0.5)
])


class DatasetWTBase(data.Dataset, ABC):
    """
    An abstract parent class that provides some common fields and methods.
    """
    def __init__(self):
        self.listData: List[Tuple[torch.Tensor, int]] = []

    def __len__(self):
        return len(self.listData)

    def __getitem__(self, index):
        itemFeature, itemLabel = self.listData[index]
        return torch.Tensor(itemFeature), itemLabel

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


class DatasetWTGeneral(DatasetWTBase):
    """
    A general balanced dataset of WT images.
    In other words, the number of samples of each fault types is equal.
    """
    def __init__(self, rootPath: str, fileList: Union[List[str], List[int], None] = None, mode='L',
                 transform=CommonTransform):
        """
        Constructor of the dataset.

        :param rootPath: root path of input data, which should contain a series of folders of label (pure number).
            Each folder contains image samples of corresponding label (not all of them may be used).
        :param fileList: list of sample names used, excluding '.png' behind.
            Default value None represents all files.
        :param mode: convert mode of PIL, default 'L' but also can be 'RGB'.
        :param transform: transform of input data, default ToTensor() then Normalize().
        """
        super().__init__()
        if fileList is not None:
            fileList = [str(name) + '.png' for name in fileList]

        for folder in os.listdir(rootPath):
            fullPath: str = os.path.join(rootPath, folder)
            if os.path.isdir(fullPath):
                for fileName in os.listdir(fullPath):
                    if fileList is None or fileName in fileList:
                        fullName = os.path.join(fullPath, fileName)
                        image = Image.open(fullName).convert(mode)
                        tensor = transform(image)
                        singleData = tensor, int(folder)
                        self.listData.append(singleData)


class DatasetWTImbalanced(DatasetWTBase):
    """
    An imbalanced dataset of WT images.
    In other words, the number of samples of some fault types is different from that of others.
    """
    def __init__(self, rootPath: str, type1: Union[int, List[int]], fileList1: Union[List[str], List[int], None] = None,
                 fileList2: Union[List[str], List[int], None] = None,
                 mode='L', transform=CommonTransform):
        """
        Constructor of the dataset.

        :param rootPath: root path of input data, which should contain a series of folders of label (pure number).
            Each folder contains image samples of corresponding label (not all of them may be used).
        :param type1: all types of label using filelist1, both single int and list accepted.
        :param fileList1: list of sample names used by type1, excluding '.png' behind.
            Default value None represents all files.
        :param fileList2: list of sample names used by other types, excluding '.png' behind.
            Default value None represents all files.
        :param mode: convert mode of PIL, default 'L' but also can be 'RGB'.
        :param transform: transform of input data, default ToTensor() then Normalize().
        """
        super().__init__()
        if type(type1) is int:
            type1 = [type1]
        if fileList1 is not None:
            fileList1 = [str(name) + '.png' for name in fileList1]
        if fileList2 is not None:
            fileList2 = [str(name) + '.png' for name in fileList2]

        for folder in os.listdir(rootPath):
            fullPath: str = os.path.join(rootPath, folder)
            if os.path.isdir(fullPath):
                if int(folder) in type1:
                    for fileName in os.listdir(fullPath):
                        if fileList1 is None or fileName in fileList1:
                            fullName = os.path.join(fullPath, fileName)
                            image = Image.open(fullName).convert(mode)
                            tensor = transform(image)
                            singleData = tensor, int(folder)
                            self.listData.append(singleData)
                else:
                    for fileName in os.listdir(fullPath):
                        if fileList2 is None or fileName in fileList2:
                            fullName = os.path.join(fullPath, fileName)
                            image = Image.open(fullName).convert(mode)
                            tensor = transform(image)
                            singleData = tensor, int(folder)
                            self.listData.append(singleData)


class DatasetWTLabeled(DatasetWTBase):
    """
    A dataset of WT images containing some type of label(s).
    """
    def __init__(self, rootPath: str, labelType: Union[int, List[int]],
                 fileList: Union[List[str], List[int], None] = None, mode='L', transform=CommonTransform):
        """
        Constructor of the dataset.

        :param rootPath: root path of input data, which should contain a series of folders of label (pure number).
            Each folder contains image samples of corresponding label (not all of them may be used).
        :param labelType: all types of label, both single int and list accepted.
        :param fileList: list of sample names used, excluding '.png' behind.
            Default value None represents all files.
        :param mode: convert mode of PIL, default 'L' but also can be 'RGB'.
        :param transform: transform of input data, default ToTensor() then Normalize().
        """
        super().__init__()
        if type(labelType) is int:
            labelType = [labelType]
        if fileList is not None:
            fileList = [str(name) + '.png' for name in fileList]

        for folder in os.listdir(rootPath):
            fullPath: str = os.path.join(rootPath, folder)
            if os.path.isdir(fullPath) and int(folder) in labelType:
                for fileName in os.listdir(fullPath):
                    if fileList is None or fileName in fileList:
                        fullName = os.path.join(fullPath, fileName)
                        image = Image.open(fullName).convert(mode)
                        tensor = transform(image)
                        singleData = tensor, int(folder)
                        self.listData.append(singleData)


class DatasetWTFilling(DatasetWTBase):
    """
    A dataset of WT images for filling experiments,
    composed of an imbalanced dataset and another filling dataset used for balancing.
    """
    def __init__(self, rootPath: str, rootPathFilling: str, type1: Union[int, List[int]],
                 fileList1: Union[List[str], List[int], None] = None,
                 fileList2: Union[List[str], List[int], None] = None,
                 fileListFilling: Union[List[str], List[int], None] = None,
                 mode='L', transform=CommonTransform):
        """
        Constructor of the dataset.

        :param rootPath: root path of input data, which should contain a series of folders of label (pure number).
            Each folder contains image samples of corresponding label (not all of them may be used).
        :param rootPathFilling: root path of filling data, which should contain a series of folders of label (pure number).
            Each folder contains image samples of corresponding label (not all of them may be used).
        :param type1: all types of label using filelist1, both single int and list accepted.
        :param fileList1: list of sample names used by type1, excluding '.png' behind.
            Default value None represents all files.
        :param fileList2: list of sample names used by other types, excluding '.png' behind.
            Default value None represents all files.
        :param fileListFilling: list of sample names used to fill fileList2, excluding '.png' behind.
            Default value None represents all files.
        :param mode: convert mode of PIL, default 'L' but also can be 'RGB'.
        :param transform: transform of input data, default ToTensor() then Normalize().
        """
        super().__init__()
        if type(type1) is int:
            type1 = [type1]
        if fileList1 is not None:
            fileList1 = [str(name) + '.png' for name in fileList1]
        if fileList2 is not None:
            fileList2 = [str(name) + '.png' for name in fileList2]
        if fileListFilling is not None:
            fileListFilling = [str(name) + '.png' for name in fileListFilling]

        for folder in os.listdir(rootPath):
            fullPath: str = os.path.join(rootPath, folder)
            if os.path.isdir(fullPath):
                if int(folder) in type1:
                    for fileName in os.listdir(fullPath):
                        if fileList1 is None or fileName in fileList1:
                            fullName = os.path.join(fullPath, fileName)
                            image = Image.open(fullName).convert(mode)
                            tensor = transform(image)
                            singleData = tensor, int(folder)
                            self.listData.append(singleData)
                else:
                    for fileName in os.listdir(fullPath):
                        if fileList2 is None or fileName in fileList2:
                            fullName = os.path.join(fullPath, fileName)
                            image = Image.open(fullName).convert(mode)
                            tensor = transform(image)
                            singleData = tensor, int(folder)
                            self.listData.append(singleData)

        for folder in os.listdir(rootPathFilling):
            fullPath: str = os.path.join(rootPathFilling, folder)
            if os.path.isdir(fullPath) and int(folder) not in type1:
                for fileName in os.listdir(fullPath):
                    if fileListFilling is None or fileName in fileListFilling:
                        fullName = os.path.join(fullPath, fileName)
                        image = Image.open(fullName).convert(mode)
                        tensor = transform(image)
                        singleData = tensor, int(folder)
                        self.listData.append(singleData)


class DatasetWTRandomFilling(DatasetWTBase):
    """
    A dataset of WT images for filling experiments,
    composed of an imbalanced dataset and another filling dataset used for balancing.
    It is different from DatasetWTFilling in that the data is randomly selected from the list.
    """
    def __init__(self, rootPath: str, rootPathFilling: str, type1: Union[int, List[int]],
                 fileList1: Union[List[str], List[int], None] = None, count1: int = 0,
                 fileList2: Union[List[str], List[int], None] = None, count2: int = 0,
                 fileListFilling: Union[List[str], List[int], None] = None, countFilling: int = 0,
                 mode='L', transform=CommonTransform):
        """
        Constructor of the dataset.

        :param rootPath: root path of input data, which should contain a series of folders of label (pure number).
            Each folder contains image samples of corresponding label (not all of them may be used).
        :param rootPathFilling: root path of filling data, which should contain a series of folders of label (pure number).
            Each folder contains image samples of corresponding label (not all of them may be used).
        :param type1: all types of label using filelist1, both single int and list accepted.
        :param fileList1: list of sample names used by type1, excluding '.png' behind.
            Default value None represents all files.
        :param fileList2: list of sample names used by other types, excluding '.png' behind.
            Default value None represents all files.
        :param fileListFilling: list of sample names used to fill fileList2, excluding '.png' behind.
            Default value None represents all files.
        :param mode: convert mode of PIL, default 'L' but also can be 'RGB'.
        :param transform: transform of input data, default ToTensor() then Normalize().
        """
        super().__init__()
        if type(type1) is int:
            type1 = [type1]
        if fileList1 is not None:
            fileList1 = [str(name) + '.png' for name in fileList1]
        if fileList2 is not None:
            fileList2 = [str(name) + '.png' for name in fileList2]
        if fileListFilling is not None:
            fileListFilling = [str(name) + '.png' for name in fileListFilling]

        for folder in os.listdir(rootPath):
            fullPath: str = os.path.join(rootPath, folder)
            if os.path.isdir(fullPath):
                if int(folder) in type1:
                    fullList1 = os.listdir(fullPath) if fileList1 is None else fileList1
                    randomList1 = random.sample(fullList1, count1)
                    for fileName in randomList1:
                        fullName = os.path.join(fullPath, fileName)
                        image = Image.open(fullName).convert(mode)
                        tensor = transform(image)
                        singleData = tensor, int(folder)
                        self.listData.append(singleData)
                else:
                    fullList2 = os.listdir(fullPath) if fileList2 is None else fileList2
                    randomList2 = random.sample(fullList2, count2)
                    for fileName in randomList2:
                        fullName = os.path.join(fullPath, fileName)
                        image = Image.open(fullName).convert(mode)
                        tensor = transform(image)
                        singleData = tensor, int(folder)
                        self.listData.append(singleData)

        for folder in os.listdir(rootPathFilling):
            fullPath: str = os.path.join(rootPathFilling, folder)
            if os.path.isdir(fullPath) and int(folder) not in type1:
                fullListFilling = os.listdir(fullPath) if fileListFilling is None else fileListFilling
                randomListFilling = random.sample(fullListFilling, countFilling)
                for fileName in randomListFilling:
                    fullName = os.path.join(fullPath, fileName)
                    image = Image.open(fullName).convert(mode)
                    tensor = transform(image)
                    singleData = tensor, int(folder)
                    self.listData.append(singleData)
