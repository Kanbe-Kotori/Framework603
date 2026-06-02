import numpy
from numpy import ndarray
from GenericDataStructures import WindowedSensorData, DiffedSensorData


def nOrderDiff(windowedData: WindowedSensorData, order: int) -> DiffedSensorData:
    assert order >= 0
    listData = []
    for data in windowedData.data:
        diffedData = numpy.zeros([windowedData.numChannel, windowedData.numLength, order+1])
        diffedData[:, :, 0] = data
        orderData = data
        for o in range(order):
            orderData = numpy.diff(orderData, axis=1)
            diffedData[:, :orderData.shape[1], o+1] = orderData
        listData.append(diffedData)
    return DiffedSensorData(listData, windowedData.label)


def nOrderDiffSingle(array: ndarray, order: int) -> ndarray:
    assert array.ndim == 2
    diffedData = numpy.zeros([array.shape[0], array.shape[1], order+1])
    diffedData[:, :, 0] = array
    orderData = array
    for o in range(order):
        orderData = numpy.diff(orderData, axis=1)
        diffedData[:, :orderData.shape[1], o+1] = orderData
    return diffedData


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
