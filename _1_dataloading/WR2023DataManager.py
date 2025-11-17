import os
import numpy
from numpy import ndarray
from pathlib import Path
from typing import Union, List, Dict, Tuple

from _1_dataloading.WR2021DataManager import WRDataStructure
from GenericDataStructures import RawSensorData

# Absolute root path
rootPath: str = os.path.join(Path(__file__).parent.parent, '_0_rawdata', 'WR2023')


def readFile(fileName: str) -> WRDataStructure:
    """
    Read data from a single txt file.

    :param fileName: file name
    :returns: an initialized Robot2021Data object
    """
    robot2021data = WRDataStructure()

    if '1_absorber_fail' in fileName:
        robot2021data.faultType = 1
    elif '1_gearbox_wear' in fileName:
        robot2021data.faultType = 2
    elif '2_roller_losing' in fileName:
        robot2021data.faultType = 3
    elif '2_tooth_broken' in fileName:
        robot2021data.faultType = 4
    elif '3_roller_losing' in fileName:
        robot2021data.faultType = 5
    elif '4_absorber_fail' in fileName:
        robot2021data.faultType = 6
    elif '4_tooth_broken' in fileName:
        robot2021data.faultType = 7
    elif 'normal' in fileName:
        robot2021data.faultType = 0
    else:
        print('Unresolvable name: ' + fileName)

    fullPath = os.path.join(rootPath, fileName)
    fullData = numpy.genfromtxt(fullPath, delimiter=',')
    for i in range(18):
        robot2021data.dictData[robot2021data.sensors[i]] = fullData[:, i]

    return robot2021data


def readAll() -> List[WRDataStructure]:
    """
    Read all readable data into memory. Normally useless in this manager.

    :return: List of WRDataStructure of all file
    """
    listData: List[WRDataStructure] = []
    for name in os.listdir(rootPath):
        listData.append(readFile(name))
    return listData


def readTrain(labelType: Union[int, List[int], None] = None) -> List[WRDataStructure]:
    """
    Read all train data into memory.

    :param labelType: type of fault, 0-7 (0 for baseline).
        Single int, list[int], None are accepted. Default None for all types of label.
    :return: List of WRDataStructure of all file
    """
    listData: List[WRDataStructure] = []
    for name in os.listdir(rootPath):
        if 'train' in name:
            listData.append(readFile(name))

    if labelType is None:
        return listData
    elif type(labelType) is int:
        labelType = [labelType]
    return [x for x in listData if x.faultType in labelType]


def readTest(labelType: Union[int, List[int], None] = None) -> List[WRDataStructure]:
    """
    Read all test data into memory.

    :param labelType: type of fault, 0-7 (0 for baseline).
        Single int, list[int], None are accepted. Default None for all types of label.
    :return: List of WRDataStructure of all file
    """
    listData: List[WRDataStructure] = []
    for name in os.listdir(rootPath):
        if 'test' in name:
            listData.append(readFile(name))

    if labelType is None:
        return listData
    elif type(labelType) is int:
        labelType = [labelType]
    return [x for x in listData if x.faultType in labelType]


def serialize(wr: WRDataStructure, unusedSensor: Union[str, List[str], None] = None, doClean: bool = True)\
        -> RawSensorData:
    """
    serialize a WRDataStructure object into a RawSensorData object.

    :param wr: a WRDataStructure object
    :param unusedSensor: sensors that will be ignored, default None.
    :param doClean: whether to clean outliers from the data, default True.
    :return: a RawSensorData object.
    """
    if unusedSensor is None:
        unusedSensor = []
    elif type(unusedSensor) is str:
        unusedSensor = [unusedSensor]

    listData = [wr.dictData[key] for key in wr.dictData.keys() if key not in unusedSensor]
    arrData = numpy.vstack(listData)
    sensorData = RawSensorData(arrData, wr.faultType)
    return sensorData if not doClean else dataClean(sensorData)


def dataClean(sensorData: RawSensorData, printInfo=False, doClean=True) -> RawSensorData:
    """
    Clean outliers from the data.

    :param sensorData: RawSensorData object to be clean.
    :param printInfo: whether print clean information in console, default False.
    :param doClean: whether really "do" clean, or just print them, default True.
    :return: RawSensorData object after clean.
    """
    indices = numpy.array([], dtype=int)
    for i in range(0, 4):  # 0-3: v1-4
        column = sensorData.data[i, :]
        mask = numpy.logical_or(column < -4000, column > 4000)
        count = numpy.sum(mask)
        if printInfo:
            print('column {}, err num：{}, pos:{}'.format(i, count, numpy.where(mask)[0]))
        indices = numpy.union1d(indices, numpy.where(mask)[0])

    for i in range(4, 8):  # 4-7: E1-4
        column = sensorData.data[i, :]
        mask = numpy.logical_or(column < 0, column > 8192)
        count = numpy.sum(mask)
        if printInfo:
            print('column {}, err num：{}, pos:{}'.format(i, count, numpy.where(mask)[0]))
        indices = numpy.union1d(indices, numpy.where(mask)[0])

    for i in range(8, 12):  # 8-11: T1-4
        column = sensorData.data[i, :]
        mask = numpy.logical_or(column < -8, column > 8)
        count = numpy.sum(mask)
        if printInfo:
            print('column {}, err num：{}, pos:{}'.format(i, count, numpy.where(mask)[0]))
        indices = numpy.union1d(indices, numpy.where(mask)[0])

    for i in [14]:  # 12-14: ax-az
        column = sensorData.data[i, :]
        mask = numpy.logical_or(column < -2, column > 0)
        count = numpy.sum(mask)
        if printInfo:
            print('column {}, err num：{}, pos:{}'.format(i, count, numpy.where(mask)[0]))
        indices = numpy.union1d(indices, numpy.where(mask)[0])

    for i in [15, 16]:  # 15-16: wx-wy
        column = sensorData.data[i, :]
        mask = numpy.logical_or(column < -8, column > 8)
        count = numpy.sum(mask)
        if printInfo:
            print('column {}, err num：{}, pos:{}'.format(i, count, numpy.where(mask)[0]))
        indices = numpy.union1d(indices, numpy.where(mask)[0])

    for i in [17]:  # 17: wz
        column = sensorData.data[i, :]
        mask = numpy.logical_or(column < -100, column > 100)
        count = numpy.sum(mask)
        if printInfo:
            print('column {}, err num：{}, pos:{}'.format(i, count, numpy.where(mask)[0]))
        indices = numpy.union1d(indices, numpy.where(mask)[0])

    if doClean:
        poolValue = (sensorData.data[:, indices - 1] + sensorData.data[:, indices + 1]) / 2
        sensorData.data[:, indices] = poolValue

    return sensorData


def simpleDataset(trainNum=1500, testNum=500, dataLen=128, seed=19260817):
    import _2_preprocessing.Normalization as N
    import _2_preprocessing.MovingWindow as MW
    from GenericDataStructures import WindowedSensorData

    numpy.random.seed(seed)

    _trainData = []

    _trainDataRaw = [serialize(dataTrain) for dataTrain in readTrain()]
    _testData = [serialize(dataTest) for dataTest in readTest()]

    _trainDataRaw, dataMin, dataMax = N.rangeNormAll(_trainDataRaw, -1, 1)
    _testData = [N.rangeNorm(t, dataMin, dataMax, -1, 1) for t in _testData]
    _testData = [MW.fixedNumber(t, dataLen, testNum) for t in _testData]

    temp7 = None
    for dataRaw in _trainDataRaw:
        if dataRaw.label == 7:
            if temp7 is None:
                temp7 = dataRaw
                continue
            else:
                dataRaw.data = numpy.concatenate((dataRaw.data, temp7.data), axis=1)

        dataMW = MW.fixedNumber(dataRaw, dataLen, trainNum)
        numpy.random.shuffle(dataMW.data)
        dataTrain = WindowedSensorData(dataMW.data[:trainNum], dataRaw.label)
        _trainData.append(dataTrain)

    return _trainData, _testData


if __name__ == '__main__':
    # Read all train data
    # datas = readTrain()
    # for data in datas:
    #     data.printInfo()
    #     # Serialize data to RawSensorData
    #     raw = serialize(data, doClean=False)
    #     # Data clean
    #     clean = dataClean(raw, True, True)
    #     # Render some column
    #     import _7_visualization.WaveformVisualization as W
    #     W.singleSensor(clean.data[17, :], './', '{}.png'.format(clean.label), tickRange=10000)

    # Render wave imgs
    import _7_visualization.WaveformVisualization as W

    data = serialize(readTrain(0)[0])
    # data = N.rangeNormAuto(data, rangeMin=-1, rangeMax=1)

    sensorGroups = [[0, 8, 4], [1, 9, 5], [2, 10, 6], [3, 11, 7], [12, 13, 14], [15, 16, 17]]
    for pos in numpy.arange(2000, 22000, 2000):
        for sensers in sensorGroups:
            slicedData = data.data[sensers, pos:pos + 501]
            minVal = numpy.min(slicedData, 1, keepdims=True)
            maxVal = numpy.max(slicedData, 1, keepdims=True)
            slicedData = 2 * (slicedData - minVal) / (maxVal - minVal) - 1

            color = ['orange', 'green', 'violet'] if sensers[0] < 12 else ['red', 'gold', 'blue']
            legend = ['Velocity', 'Motor torque', 'Encoder pulse']
            if sensers[0] == 12:
                legend = ['X', 'Y', 'Z']
            if sensers[0] == 15:
                legend = ['X', 'Y', 'Z']

            W.multiSensor3D(slicedData, './vis_2023/{}'.format(pos), str(sensers), colorList=color, sensorNames=legend)

    # Render the posterior graph based on Pearson correlation coefficient
    # import matplotlib.pyplot as plt
    # import seaborn as sb
    # import _2_preprocessing.Normalization as N
    # import _2_preprocessing.GraphUtils as G
    # datas = [serialize(data) for data in readTrain()]
    # datas, _, _ = N.rangeNormAll(datas, -1, 1)
    # for data in datas:
    #     beta1 = 1e-4
    #     betaT = 0.02
    #     T = 1000
    #
    #     betas = numpy.linspace(beta1, betaT, T)
    #     alphas = 1 - betas
    #     alphas_cumprod = numpy.cumprod(alphas)
    #
    #     alpha_t = alphas_cumprod[50 - 1]
    #     print(alpha_t)
    #     noise = numpy.random.randn(*data.data.shape)
    #     noisyData = numpy.sqrt(alpha_t) * data.data + numpy.sqrt(1 - alpha_t) * noise
    #
    #     corrMatrix = numpy.corrcoef(noisyData)
    #     # corrMatrix = G.degreeNorm(corrMatrix)

        # sb.set(rc={"font.sans-serif": 'Times New Roman'})
        # sb.set(rc={"font.size": 12})
        # plt.figure(figsize=[10, 8])
        # cm = sb.heatmap(corrMatrix, annot=True, fmt=".2f", cmap='PiYG', vmin=-1, vmax=1)
        # cm.collections[0].colorbar.ax.tick_params(labelsize=24)
        # plt.xticks(fontsize=24)
        # plt.yticks(fontsize=24)
        # plt.savefig('./vis_2023/corr/noisy_{}.png'.format(data.label))

