import tkinter as tk
from App import App

import _1_dataloading.WR603ADataManager as WR603A
import _2_preprocessing.Normalization as N


def main():
    fullData = [WR603A.serialize(data) for data in WR603A.readAll()]
    normalizedData, _ = N.scaleNormAll(fullData)
    data = None
    for singleData in normalizedData:
        if singleData.label == 1:
            data = singleData

    root = tk.Tk()
    app = App(root, data)

    # Set data and start plot update
    app.update_plot()

    root.mainloop()


if __name__ == "__main__":
    main()
