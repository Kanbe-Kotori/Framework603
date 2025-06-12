import time
import numpy
import tkinter as tk
import PIL.Image
import PIL.ImageTk
import cv2
import matplotlib
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
from matplotlib.figure import Figure
from GenericDataStructures import RawSensorData
from _3_processing.Correlation import pearson

matplotlib.use("TkAgg")


class App:
    def __init__(self, root, data):
        self.root = root
        self.root.title("Wheeled Robot Fault Diagnosis GUI")
        self.root.geometry("1600x900")

        self.left_frame = None
        self.center_frame = None
        self.right_frame = None

        self.sensor_plot_frame = None
        self.figures = []
        self.canvases = []
        self.diagnosis_text = None
        self.diagnosis_label = None
        self.start_button = None
        self.choose_button = None
        self.time_label = None

        self.data: RawSensorData = data
        self.windowSize = 128
        self.curIdx = 0
        self.updateInterval = 40
        self.start_time = None
        self.sampling_rate = 100
        self.last_pearson_segment = -1

        self.initLayout()
        self.update_time()
        self.update_video()

    def initLayout(self):
        # Frames
        self.left_frame = tk.Frame(self.root, width=400, height=900)
        self.left_frame.pack(side=tk.LEFT, fill=tk.Y)

        self.center_frame = tk.Frame(self.root)
        self.center_frame.pack(side=tk.LEFT, expand=True, fill=tk.BOTH)

        self.right_frame = tk.Frame(self.root, width=300, height=900)
        self.right_frame.pack(side=tk.RIGHT, fill=tk.Y)

        # Left frame components
        self.time_label = tk.Label(self.left_frame, text="", font=("Helvetica", 14))
        self.time_label.pack(pady=10)

        self.choose_button = tk.Button(self.left_frame, text="Choose Model (.pkl)", command=self.choose_file)
        self.choose_button.pack(pady=10)

        self.start_button = tk.Button(self.left_frame, text="Start Playback", command=self.start_playback)
        self.start_button.pack(pady=10)

        self.diagnosis_label = tk.Label(self.left_frame, text="Fault Diagnosis Info", font=("Helvetica", 12))
        self.diagnosis_label.pack(pady=10)

        self.diagnosis_text = tk.Text(self.left_frame, height=20, width=35)
        self.diagnosis_text.pack(pady=5)
        self.diagnosis_text.insert(tk.END, "Diagnosis results will appear here...")

        # Center frame - upper: 2x2 Matplotlib plots
        self.sensor_plot_frame = tk.Frame(self.center_frame)
        self.sensor_plot_frame.pack(side=tk.TOP, expand=True, fill=tk.BOTH)

        for i in range(4):
            fig = Figure(figsize=(4.5, 2))
            ax = fig.add_subplot(111)
            ax.set_title(f"Sensor {i + 1} Waveform")
            canvas = FigureCanvasTkAgg(fig, master=self.sensor_plot_frame)
            canvas.get_tk_widget().grid(row=i // 2, column=i % 2, padx=5, pady=5, sticky="nsew")
            self.figures.append(fig)
            self.canvases.append(canvas)

        # Center frame - bottom: video player
        self.video_canvas = tk.Canvas(self.center_frame, height=480)
        self.video_canvas.pack(side=tk.BOTTOM, fill=tk.X)

        self.video_cap = cv2.VideoCapture("./video.mp4")

        # Right frame components
        # Pearson plot
        self.pearson_fig = Figure(figsize=(4, 3))
        self.pearson_ax = self.pearson_fig.add_subplot(111)
        self.pearson_ax.set_title("Pearson Coefficient")
        self.pearson_canvas = FigureCanvasTkAgg(self.pearson_fig, master=self.right_frame)
        self.pearson_canvas.get_tk_widget().pack(pady=10)

        # Fixed image
        img = PIL.Image.open("./logo.png")
        img = img.resize((200, 200))
        self.imgtk = PIL.ImageTk.PhotoImage(img)
        self.image_label = tk.Label(self.right_frame, image=self.imgtk)
        self.image_label.pack(pady=10)

        # Another similar plot
        self.similar_fig = Figure(figsize=(4, 3))
        self.similar_ax = self.similar_fig.add_subplot(111)
        self.similar_ax.set_title("Similarity Coefficient")
        self.similar_canvas = FigureCanvasTkAgg(self.similar_fig, master=self.right_frame)
        self.similar_canvas.get_tk_widget().pack(pady=10)

    def update_time(self):
        current_time = time.strftime("%Y-%m-%d %H:%M:%S")
        self.time_label.config(text=current_time)
        self.root.after(1000, self.update_time)

    def choose_file(self):
        file_path = tk.filedialog.askopenfilename(filetypes=[("Pickle files", "*.pkl")])
        if file_path:
            print(f"Selected model: {file_path}")
            self.diagnosis_text.insert(tk.END, f"\nSelected model: {file_path}")

    def start_playback(self):
        if self.data is None:
            print("No data loaded!")
            self.diagnosis_text.insert(tk.END, "\nNo data loaded! Please load data first.")
            return

        print("Starting playback...")
        self.diagnosis_text.insert(tk.END, "\nStarting playback...")

        self.start_time = time.time()
        self.curIdx = 0  # Reset current_index
        self.update_plot()  # Start updating plot

    def update_video(self):
        ret, frame = self.video_cap.read()
        if ret:
            frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            img = PIL.Image.fromarray(frame)
            img = img.resize((640, 480))
            imgtk = PIL.ImageTk.PhotoImage(image=img)
            self.video_canvas.create_image(0, 0, anchor=tk.NW, image=imgtk)
            self.video_canvas.imgtk = imgtk
        else:
            self.video_cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
        self.root.after(30, self.update_video)

    def update_plot(self):
        if self.data is None or self.start_time is None:
            return  # No data or not started yet

        elapsed_time = time.time() - self.start_time
        current_index = int(elapsed_time * self.sampling_rate)

        self.curIdx = current_index

        # Draw plots
        self._plot_sensor(self.figures[0].axes[0],
                          channels=range(0, 4),
                          title="Velocity Signal Status",
                          legends=["v1", "v2", "v3", "v4"])
        self._plot_sensor(self.figures[1].axes[0],
                          channels=range(4, 8),
                          title="Voltage Signal Status",
                          legends=["u1", "u2", "u3", "u4"])
        self._plot_sensor(self.figures[2].axes[0],
                          channels=range(8, 12),
                          title="Current Signal Status",
                          legends=["u1", "u2", "u3", "u4"])
        self._plot_sensor(self.figures[3].axes[0],
                          channels=range(12, 18),
                          title="IMU Signal Status",
                          legends=["ax", "ay", "az", "wx", "wy", "wz"])

        # Pearson calculation
        current_segment = self.curIdx // self.windowSize

        # Pearson calculation: only when entering new segment AND index >= 128
        if (current_segment != self.last_pearson_segment) and (self.curIdx >= self.windowSize):
            segment_start = current_segment * self.windowSize
            segment_end = segment_start + self.windowSize

            # Clamp to data length
            segment_end = min(segment_end, self.data.getLength())

            # Extract segment
            segment = self.data.data[:, segment_start:segment_end]
            matrix = pearson(segment)
            self._plot_pearson(matrix)

            # Mark segment as computed
            self.last_pearson_segment = current_segment

        # Schedule next update
        self.root.after(self.updateInterval, self.update_plot)

    def _plot_sensor(self, ax, channels, title, legends):
        ax.clear()
        ax.set_title(title)
        ax.set_xlim(0, 128)
        ax.set_ylim(-1, 1)

        curPosInWindow = self.curIdx % self.windowSize
        windowStart = self.curIdx - curPosInWindow
        gapSize = 4

        xLeft = numpy.arange(windowStart, windowStart + curPosInWindow)
        if windowStart >= self.windowSize:
            xRight = numpy.arange(windowStart - self.windowSize + curPosInWindow + gapSize, windowStart)
            xRightPlot = xRight - (windowStart - self.windowSize)
        else:
            xRight = numpy.array([])
            xRightPlot = numpy.array([])

        for i, ch in enumerate(channels):
            if ch < self.data.numChannel:
                yLeft = self.data.data[ch, xLeft] if len(xLeft) > 0 else []
                ax.plot(xLeft - windowStart, yLeft, label=legends[i])

                yRight = self.data.data[ch, xRight] if len(xRight) > 0 else []
                ax.plot(xRightPlot, yRight)  # linestyle="--"

        ax.axvline(x=curPosInWindow, color="red", linestyle=":", linewidth=2)
        ax.legend(loc="upper right")

        canvas = self.canvases[self.figures.index(ax.figure)]
        canvas.draw()

    def _plot_pearson(self, matrix):
        self.pearson_ax.clear()
        self.pearson_ax.set_title("Pearson Coefficient")

        if hasattr(self, "bar"):
            self.bar.remove()

        cax = self.pearson_ax.imshow(matrix, vmin=-1, vmax=1, cmap="bwr")
        self.bar = self.pearson_fig.colorbar(cax, ax=self.pearson_ax)

        self.pearson_canvas.draw()

    def __del__(self):
        if hasattr(self, 'video_cap') and self.video_cap.isOpened():
            self.video_cap.release()
