import numpy as np
import matplotlib.pyplot as plt


def gaussian2d(x, y, mu, sigma):
    return (1 / (2 * np.pi * sigma ** 2)) * np.exp(-((x - mu[0]) ** 2 + (y - mu[1]) ** 2) / (2 * sigma ** 2))


def renderGaussian2d():
    x = np.linspace(-3, 3, 50)
    y = np.linspace(-3, 3, 50)
    x, y = np.meshgrid(x, y)

    # calc gaussian value
    mu = [0, 0]
    sigma = 1
    z = gaussian2d(x, y, mu, sigma)

    fig = plt.figure()
    ax = fig.add_subplot(111, projection='3d')
    ax.plot_surface(x, y, z, cmap='ocean')
    ax.set_axis_off()

    # plt.show()
    plt.savefig('gaussian_2d.png', transparent=True, bbox_inches='tight', pad_inches=0)
