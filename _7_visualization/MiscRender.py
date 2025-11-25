import numpy as np
import matplotlib.pyplot as plt


def gaussian1d(length=2000, mu=0, sigma=1):
    return np.random.normal(mu, sigma, length)


def gaussian1dWithDrift(length=2000, start=0, end=1, mu=0, sigma=0.05):
    return np.linspace(start, end, length) + np.random.normal(mu, sigma, length)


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


if __name__ == '__main__':
    import _7_visualization.WaveformVisualization as W
    W.singleSensor(gaussian1d(), './render/', 'noise', 'goldenrod', False)
    W.singleSensor(gaussian1dWithDrift(), './render/', 'drift', 'b', False)
