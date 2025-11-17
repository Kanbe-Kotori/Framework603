import os
import numpy
import PIL.Image as Image
import skimage.metrics as metrics


def sequentialCalc(path1: str, path2: str, metric: str) -> float:
    """
    Calculate a certain metric for two sets of images in order.
    'In order' means that the i-th image in the first set is only compared to the i-th image in the second set.
    This approach is faster but may lead to the problem that the image sequence affects the result.

    :param path1:
    :param path2: path of two sets of pictures
    :param metric: the metric to be used. Can be 'MSE', 'SSIM', 'PSNR'.
        'MSE'  represents mean squared error.
        'SSIM' represents structural similarity.
        'PSNR' represents peak signal noise ratio.
    :return: mean value of the list of metrics.
    """
    listIMG1: list[numpy.ndarray] = []
    listIMG2: list[numpy.ndarray] = []

    for fileName in os.listdir(path1):
        fullName = os.path.join(path1, fileName)
        img = Image.open(fullName).convert('L')
        listIMG1.append(numpy.array(img))
        img.close()

    for fileName in os.listdir(path2):
        fullName = os.path.join(path2, fileName)
        img = Image.open(fullName).convert('L')
        listIMG2.append(numpy.array(img))
        img.close()

    f = None
    if metric.lower() == 'mse':
        f = metrics.mean_squared_error
    elif metric.lower() == 'ssim':
        f = metrics.structural_similarity
    elif metric.lower() == 'psnr':
        f = metrics.peak_signal_noise_ratio

    listDist: list[float] = []
    if f is not None:
        listDist = [f(a, b) for (a, b) in zip(listIMG1, listIMG2)]

    array = numpy.asarray(listDist)
    mean = array.mean()
    var = array.var()
    print('average metric: ' + str(mean) + '±' + str(var))
    return mean


def combinedCalc(path1: str, path2: str, metric: str) -> float:
    """
    Calculate a certain metric for two sets of images by combination.
    'By combination' means that every image in the first set is compared to every image in the second set.
    This approach is slower but avoids the problem of image order affecting the results.

    :param path1:
    :param path2: path of two sets of pictures
    :param metric: the metric to be used. Can be 'MSE', 'SSIM', 'PSNR'.
        'MSE'  represents mean squared error.
        'SSIM' represents structural similarity.
        'PSNR' represents peak signal noise ratio.
    :return: mean value of the list of metrics.
    """
    listIMG1: list[numpy.ndarray] = []
    listIMG2: list[numpy.ndarray] = []

    for fileName in os.listdir(path1):
        fullName = os.path.join(path1, fileName)
        img = Image.open(fullName).convert('L')
        listIMG1.append(numpy.array(img))
        img.close()

    for fileName in os.listdir(path2):
        fullName = os.path.join(path2, fileName)
        img = Image.open(fullName).convert('L')
        listIMG2.append(numpy.array(img))
        img.close()

    f = None
    if metric.lower() == 'mse':
        f = metrics.mean_squared_error
    elif metric.lower() == 'ssim':
        f = metrics.structural_similarity
    elif metric.lower() == 'psnr':
        f = metrics.peak_signal_noise_ratio

    listDist: list[float] = []
    if f is not None:
        listDist = [f(a, b) for a in listIMG1 for b in listIMG2]

    array = numpy.asarray(listDist)
    mean = array.mean()
    var = array.var()
    print('average metric: ' + str(mean) + '±' + str(var))
    return mean


if __name__ == '__main__':
    """
    Some sample code.
    """
    sequentialCalc('../_3_processing/result/dataTrain/0',
                   '../_3_processing/result/dataTrain/1',
                   'PSNR')

    combinedCalc('../_3_processing/result/dataTrain/0',
                 '../_3_processing/result/dataTrain/1',
                 'PSNR')
