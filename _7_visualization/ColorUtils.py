import matplotlib.pyplot as plt
import matplotlib.colors as colors


def genColorDict(num: int, cmap='rainbow'):
    map_color = {}
    for i in range(num):
        value = i / num
        cmap = plt.get_cmap(cmap)
        color = colors.to_hex(cmap(value))
        map_color[i] = color
    return map_color
