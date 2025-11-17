import os.path

import PIL.Image
import numpy
import torch


def guassian_kernel(source, target, kernel_mul=2.0, kernel_num=5, fix_sigma=None):
    """
    Transform the source domain data and target domain data into kernel matrices.

    :param source: source domain data
    :param target: target domain data, usually of the same length as source domain data.
    :param kernel_mul:
    :param kernel_num: parameters m and n for the Gaussian kernel
    :param fix_sigma: sigma value for different Gaussian kernels
    :return: sum of multiple kernel matrices
    """
    # Find the number of rows in the matrix.
    n_samples = int(source.size()[0]) + int(target.size()[0])
    # Merge source and target along the column axis.
    total = torch.cat([source, target], dim=0)  #
    # Make (n+m) copies of total.
    total0 = total.unsqueeze(0).expand(int(total.size(0)), int(total.size(0)), int(total.size(1)))
    # Duplicate each row of total for (n+m) times, i.e., expand each entry into (n+m) copies.
    total1 = total.unsqueeze(1).expand(int(total.size(0)), int(total.size(0)), int(total.size(1)))
    # Calculate the sum between any two entries and obtain a matrix where the coordinate (i,j) represents
    # the L2 distance between the i-th and j-th rows of 'total'.
    # Obviously, when i==j, the distance is 0.
    L2_distance = ((total0 - total1) ** 2).sum(2)
    # Adjust the value of sigma in the Gaussian kernel function.
    if fix_sigma:
        bandwidth = fix_sigma
    else:
        bandwidth = torch.sum(L2_distance.data) / (n_samples ** 2 - n_samples)
    # Obtain kernel_num bandwidth values by taking kernel_mul as a multiplier and fix_sigma as the median.
    # For example, when fix_sigma is 1, the bandwidth values can be obtained as [0.25, 0.5, 1, 2, 4].
    bandwidth /= kernel_mul ** (kernel_num // 2)
    bandwidth_list = [bandwidth * (kernel_mul ** i) for i in range(kernel_num)]
    # Mathematical expression of Gaussian kernel function:
    # K(x,y) = exp(-||x-y||^2/(2*sigma^2))
    kernel_val = [torch.exp(-L2_distance / bandwidth_temp) for bandwidth_temp in bandwidth_list]
    # Obtain the final kernel matrix.
    return sum(kernel_val)


def mmd_rbf(source, target, kernel_mul=2.0, kernel_num=5, fix_sigma=None):
    """
    Calculate the MMD distance between the source domain data and the target domain data.

    :param source: source domain data
    :param target: target domain data, usually of the same length as source domain data.
    :param kernel_mul:
    :param kernel_num: parameters m and n for the Gaussian kernel
    :param fix_sigma: sigma value for different Gaussian kernels
    :return: MMD loss
    """
    batch_size = int(source.size()[0])
    kernels = guassian_kernel(source, target,
                              kernel_mul=kernel_mul, kernel_num=kernel_num, fix_sigma=fix_sigma)
    XX = kernels[:batch_size, :batch_size]
    YY = kernels[batch_size:, batch_size:]
    XY = kernels[:batch_size, batch_size:]
    YX = kernels[batch_size:, :batch_size]
    loss = torch.mean(XX + YY - XY - YX)
    return loss


if __name__ == '__main__':
    """
    Some sample code.
    """
    for gan in ['aae', 'dcgan', 'ddpm', 'vgan', 'wgangp', 'ilofgan', 'macgan2', 'cvaegan']:
        print(gan)
        for fault in range(1, 5):
            path1: str = '../_4_model/gan2d/resultPT500/' + gan + '/sample/' + str(fault)
            path2: str = '../_3_processing/resultPT500_1600/dataTest/' + str(fault)
            listIMG1: list[numpy.ndarray] = []
            listIMG2: list[numpy.ndarray] = []
            for file in range(360):  # Need very large memory!!
                fileName = str(file) + '.png'
                fullName1 = os.path.join(path1, fileName)
                fullName2 = os.path.join(path2, fileName)
                img1 = PIL.Image.open(fullName1).convert('L')
                img2 = PIL.Image.open(fullName2).convert('L')
                listIMG1.append(numpy.array(img1).flatten())
                listIMG2.append(numpy.array(img2).flatten())
                img1.close()
                img2.close()

            list1 = torch.asarray(listIMG1)
            list2 = torch.asarray(listIMG2)
            print(mmd_rbf(list1, list2).item())
