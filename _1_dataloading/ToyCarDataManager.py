import os
import numpy
import pandas as pd
from numpy import ndarray
from pathlib import Path
from typing import Union, List, Dict, Tuple

from GenericDataStructures import RawSensorData
from _3_processing.dataset import Dataset1D

# Absolute root path
rootPath: str = os.path.join(Path(__file__).parent.parent, '_0_rawdata', 'ToyCar')


class ToyCarDataStructure:
    """
    Data structure used to store data in a single npz file in memory.

    When initializing, all fields are default values, which need to be manually assigned later.
    """

    def __init__(self):
        # Sampling frequency, 100Hz for all samples
        self.frequency: int = 20
        # Fault type, which can be 0 for 06191, 1 for 06192, 2 for 06193, 3 for 06194, 4 for 06195, 5 for noisy,
        # and 6 for noisy2.
        self.faultType: int = -1
        # Dict of vibration signal data.
        self.dictData: Dict[str, ndarray] = dict()
        # Type of sensors. 'v*' for wheel velocity, 'u*' for voltage, 'i*' for current,
        # 'a*' for acceleration, and 'w*' for angular velocity.
        self.sensors: List[str] = ['v1', 'v2', 'u1', 'u2', 'ax', 'ay', 'az', 'wx', 'wy', 'wz']

    def printInfo(self):
        """
        Print some basic information of this object
        """
        print(
            'fault type: {},'.format(self.faultType),
            'sensor numbers: {},'.format(len(self.dictData)),
            'data length (v1): {}'.format(len(self.dictData['v1']))
        )


def labeledFault(labelType: int) -> ToyCarDataStructure:
    assert labelType in range(0, 5)
    number = "0619" + str(labelType+1)
    imu_path = os.path.join(rootPath, f"ImuRawData{number}.csv")
    speed_path = os.path.join(rootPath, f"SpeedAndPwm{number}.csv")
    imu_df = pd.read_csv(imu_path, sep='\t|,', engine='python')
    speed_df = pd.read_csv(speed_path, sep='\t|,', engine='python')

    dataStruct = ToyCarDataStructure()
    dataStruct.faultType = labelType

    dataStruct.dictData = {
        'v1': speed_df['field.Left_speed'].to_numpy(),
        'v2': speed_df['field.Right_speed'].to_numpy(),
        'u1': speed_df['field.Moto_PWM_Left'].to_numpy(),
        'u2': speed_df['field.Moto_PWM_Right'].to_numpy(),
        'ax': imu_df['field.Acc_X_data'].to_numpy(),
        'ay': imu_df['field.Acc_Y_data'].to_numpy(),
        'az': imu_df['field.Acc_Z_data'].to_numpy(),
        'wx': imu_df['field.Gyro_X_data'].to_numpy(),
        'wy': imu_df['field.Gyro_Y_data'].to_numpy(),
        'wz': imu_df['field.Gyro_Z_data'].to_numpy()
    }

    return dataStruct


def labeledFault2(labelType: int) -> ToyCarDataStructure:

    assert labelType in [5, 6]
    filename = "data_noisy.csv" if labelType == 5 else "data_noisy1.csv"
    file_path = os.path.join(rootPath, filename)
    df = pd.read_csv(file_path, sep='\t|,', engine='python')

    dataStruct = ToyCarDataStructure()
    dataStruct.faultType = labelType

    dataStruct.dictData = {
        'v1': df['field.Left_speed'].to_numpy(),
        'v2': df['field.Right_speed'].to_numpy(),
        'u1': df['field.Moto_PWM_Left'].to_numpy(),
        'u2': df['field.Moto_PWM_Right'].to_numpy(),
        'ax': df['field.Acc_X_data'].to_numpy(),
        'ay': df['field.Acc_Y_data'].to_numpy(),
        'az': df['field.Acc_Z_data'].to_numpy(),
        'wx': df['field.Gyro_X_data'].to_numpy(),
        'wy': df['field.Gyro_Y_data'].to_numpy(),
        'wz': df['field.Gyro_Z_data'].to_numpy()
    }

    return dataStruct


def labeledFaults(labelTypes: List[int]) -> List[ToyCarDataStructure]:
    results: List[ToyCarDataStructure] = []

    for l in labelTypes:
        assert l in range(0, 7)
        if l in range(0, 5):
            data = labeledFault(l)
        else:
            data = labeledFault2(l)
        results.append(data)

    return results


def readAll() -> List[ToyCarDataStructure]:
    return labeledFaults(list(range(0, 7)))


def serialize(ds: ToyCarDataStructure, unusedSensor: Union[str, List[str], None] = None) -> RawSensorData:
    if unusedSensor is None:
        unusedSensor = []
    elif type(unusedSensor) is str:
        unusedSensor = [unusedSensor]

    listData = [ds.dictData[key] for key in ds.dictData.keys() if key not in unusedSensor]
    arrData = numpy.vstack(listData)
    return RawSensorData(arrData, ds.faultType)


def getTrainFromNpy() -> Dataset1D.Dataset1D:
    """
    (10240, 18, 100)
    """
    x_train = numpy.load(os.path.join(rootPath, 'x_train.npy'))
    y_train = numpy.load(os.path.join(rootPath, 'y_train.npy'))
    return Dataset1D.NDArrayHandler2(x_train, y_train)


def getTestFromNpy() -> Dataset1D.Dataset1D:
    """
    (5120, 18, 100)
    """
    x_test = numpy.load(os.path.join(rootPath, 'x_test.npy'))
    y_test = numpy.load(os.path.join(rootPath, 'y_test.npy'))
    return Dataset1D.NDArrayHandler2(x_test, y_test)


def getAdjMatrix(unusedSensor: Union[str, List[str], None] = None) -> ndarray:
    """
    Get priority adjacency matrix of the set.

    :param unusedSensor: sensors that will be ignored, default None.
    :return: adjacency matrix.
    """
    allSensors = ['v1', 'v2', 'u1', 'u2', 'ax', 'ay', 'az', 'wx', 'wy', 'wz']
    conns: List[Tuple[str, str]] = [
        ('v1', 'v2'), ('v1', 'u1'), ('v2', 'u2'),
        ('v1', 'ax'), ('v2', 'ax'),
        ('v1', 'wz'), ('v2', 'wz'),
        ('ax', 'ay'), ('ax', 'az'), ('ay', 'az'),
        ('wx', 'wy'), ('wx', 'wz'), ('wy', 'wz'),
        ('ax', 'wz'), ('ay', 'wz'), ('ax', 'wx')
    ]

    if unusedSensor is None:
        unusedSensor = []
    elif type(unusedSensor) is str:
        unusedSensor = [unusedSensor]
    usedSensor = [s for s in allSensors if s not in unusedSensor]

    matrix = numpy.eye(len(usedSensor))
    for n1, n2 in conns:
        if n1 in usedSensor and n2 in usedSensor:
            i = usedSensor.index(n1)
            j = usedSensor.index(n2)
            matrix[i][j] = matrix[j][i] = 1
    return matrix


if __name__ == '__main__':
    # Read all data
    datas = readAll()
    for data in datas:
        data.printInfo()
        raw = serialize(data)
        # Print rest number of sensors
        print(raw.numChannel)

    # import _2_preprocessing.MovingWindow as MW
    # fullData = [serialize(data) for data in datas]
    # samples = [MW.noOverLap(nData, 128, 0, 1) for nData in fullData]
    # for s in samples:
    #     print("label {} samples: {}*{}*{}".format(s.label, len(s.data), s.numChannel, s.numLength))

    # Render wave imgs
    import _2_preprocessing.Normalization as N
    import _7_visualization.WaveformVisualization as W

    fullData = [serialize(data) for data in readAll()]
    # normalizedData = [N.rangeNormAuto(data, -1, 1) for data in fullData]

    colors = ['r'] * 2 + ['g'] * 2 + ['c'] * 3 + ['purple'] * 3
    for data in fullData:
        for ch in range(10):
            slicedData = data.data[ch, :]
            # minVal = numpy.min(slicedData, keepdims=True)
            # maxVal = numpy.max(slicedData, keepdims=True)
            # slicedData = 2 * (slicedData - minVal) / (maxVal - minVal + 1e-8) - 1

            W.singleSensor(slicedData, './vis_toy/{}'.format(data.label), str(ch), colors[ch], False)
