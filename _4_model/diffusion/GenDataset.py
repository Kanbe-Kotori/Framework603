import numpy
import copy
import GenericDataStructures

import _1_dataloading.WR2021DataManager as WR2021
import _1_dataloading.WR2023DataManager as WR2023
import _2_preprocessing.Normalization as N
import _2_preprocessing.MovingWindow as MW


def genWR2021Dataset(trainNum=30, evalNum=300, testNum=450, dataLen=128):
    baselineData = [WR2021.serialize(data) for data in WR2021.labeledFault(0)]
    baselineTrain = copy.deepcopy(baselineData[0])
    baselineTrain.data = baselineTrain.data[:, :evalNum * dataLen]
    baselineTest = copy.deepcopy(baselineData[0])
    baselineTest.data = baselineTest.data[:, evalNum * dataLen:testNum * dataLen]

    _trainData = [baselineTrain]
    _evalData = []
    _testData = [baselineTest]

    for _faultType in range(1, 6):
        singleFaultData = [WR2021.serialize(data) for data in WR2021.labeledFault(_faultType)]
        faultTrain = copy.deepcopy(singleFaultData[0])
        faultTrain.data = faultTrain.data[:, :trainNum * dataLen]
        _trainData.append(faultTrain)

        faultEval = copy.deepcopy(singleFaultData[0])
        faultEval.data = faultEval.data[:, trainNum * dataLen:evalNum * dataLen]
        _evalData.append(faultEval)

        faultTest = copy.deepcopy(singleFaultData[0])
        faultTest.data = faultTest.data[:, evalNum * 128:testNum * 128]
        _testData.append(faultTest)

    _trainData, dataMin, dataMax = N.rangeNormAll(_trainData, -1, 1)
    _evalData = [N.rangeNorm(e, dataMin, dataMax, -1, 1) for e in _evalData]
    _testData = [N.rangeNorm(t, dataMin, dataMax, -1, 1) for t in _testData]

    _trainData = [MW.noOverLap(t, dataLen) for t in _trainData]
    _evalData = [MW.noOverLap(e, dataLen) for e in _evalData]
    _testData = [MW.noOverLap(t, dataLen) for t in _testData]

    return _trainData, _evalData, _testData


def genWR2021DatasetRand(trainNum=60, evalNum=300, testNum=450, dataLen=128, seed=19260817):
    numpy.random.seed(seed)

    _trainData = []
    _evalData = []
    _testData = []

    allData = [WR2021.serialize(data) for data in WR2021.readAll()]
    allData, _, _ = N.rangeNormAll(allData, -1, 1)
    allData = [MW.fixedNumber(d, dataLen, testNum) for d in allData]

    for data in allData:
        numpy.random.shuffle(data.data)
        if data.label == 0:
            dataTrain = GenericDataStructures.WindowedSensorData(data.data[:evalNum], data.label)
            dataTest = GenericDataStructures.WindowedSensorData(data.data[evalNum:testNum], data.label)
            _trainData.append(dataTrain)
            _testData.append(dataTest)
        else:
            dataTrain = GenericDataStructures.WindowedSensorData(data.data[:trainNum], data.label)
            dataEval = GenericDataStructures.WindowedSensorData(data.data[trainNum:evalNum], data.label)
            dataTest = GenericDataStructures.WindowedSensorData(data.data[evalNum:testNum], data.label)
            _trainData.append(dataTrain)
            _evalData.append(dataEval)
            _testData.append(dataTest)

    return _trainData, _evalData, _testData


def genWR2023DatasetRand(trainNum=500, evalNum=1000, testNum=500, dataLen=128, seed=19260817):
    numpy.random.seed(seed)

    _trainData = []
    _evalData = []

    _trainEvalData = [WR2023.serialize(data) for data in WR2023.readTrain()]
    _testData = [WR2023.serialize(data) for data in WR2023.readTest()]
    _trainEvalData, dataMin, dataMax = N.rangeNormAll(_trainEvalData, -1, 1)
    _testData = [N.rangeNorm(t, dataMin, dataMax, -1, 1) for t in _testData]
    _testData = [MW.fixedNumber(t, dataLen, testNum) for t in _testData]

    temp7 = None
    for data in _trainEvalData:
        if data.label == 0:
            dataMW = MW.fixedNumber(data, dataLen, evalNum)
            numpy.random.shuffle(dataMW.data)
            dataMW.data = dataMW.data[:trainNum]
            _trainData.append(dataMW)
        else:
            if data.label == 7:
                if temp7 is None:
                    temp7 = data
                    continue
                else:
                    data.data = numpy.concatenate((data.data, temp7.data), axis=1)
            if evalNum > 0:
                dataMW = MW.fixedNumber(data, dataLen, evalNum)
                numpy.random.shuffle(dataMW.data)
                dataTrain = GenericDataStructures.WindowedSensorData(
                    dataMW.data[:trainNum], data.label
                )
                dataEval = GenericDataStructures.WindowedSensorData(
                    dataMW.data[trainNum:evalNum], data.label
                )
                _trainData.append(dataTrain)
                _evalData.append(dataEval)
            else:
                dataMW = MW.fixedNumber(data, dataLen, trainNum)
                numpy.random.shuffle(dataMW.data)
                dataTrain = GenericDataStructures.WindowedSensorData(
                    dataMW.data[:trainNum], data.label
                )
                _trainData.append(dataTrain)

    return _trainData, _evalData, _testData
