import numpy
from numpy import ndarray
from GenericDataStructures import WindowedSensorData, DiffedSensorData


def nOrderDiff(windowedData: WindowedSensorData, order: int) -> DiffedSensorData:
    assert order > 0
    listData = []
    for data in windowedData.data:
        listDiffedData = [data]
        for o in range(order):
            diffedData = numpy.diff(listDiffedData[-1], axis=1)
            diffedData = numpy.pad(diffedData, ((0, 0), (0, 1)), mode='constant', constant_values=0)
            listDiffedData.append(diffedData)
        listData.append(numpy.stack(listDiffedData, axis=2))
    return DiffedSensorData(listData, windowedData.label)


if __name__ == '__main__':
    import _1_dataloading.WR2021DataManager as WR
    import _2_preprocessing.Normalization as N
    import _2_preprocessing.MovingWindow as MW

    fullData = [WR.serialize(data, unusedSensor=['E1', 'E2', 'E3', 'E4']) for data in WR.readAll()]
    nData, _ = N.scaleNormAll(fullData)
    wData = [MW.fixedNumber(data, 128, 5) for data in nData]
    # Show how to do n-order diff
    dData = [nOrderDiff(data, 3) for data in wData]
    # Show some results
    for d in dData:
        print(len(d), d.numNode, d.numLength, d.numDiff)
