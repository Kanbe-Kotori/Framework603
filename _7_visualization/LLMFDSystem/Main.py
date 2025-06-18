import tkinter as tk
from App import App

import _1_dataloading.WR603ADataManager as WR603A
import _2_preprocessing.Normalization as N


def main():
    fullData = [WR603A.serialize(data) for data in WR603A.readAll()]
    _, scale = N.scaleNormAll(fullData)
    data = WR603A.serialize(WR603A.readExternalFile('./mis_gunzi.npz', 3))
    data = N.scaleNorm(data, scale)

    root = tk.Tk()
    app = App(root, data)
    app.updatePlot()

    root.mainloop()


if __name__ == "__main__":
    main()
