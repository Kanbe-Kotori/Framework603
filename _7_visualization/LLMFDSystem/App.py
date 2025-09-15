import threading
import time
import imageio
import numpy
import tkinter as tk
import PIL.Image
import PIL.ImageTk
import cv2
import matplotlib
import torch
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
from matplotlib.figure import Figure
from GenericDataStructures import RawSensorData
from _3_processing.Correlation import pearson
from _4_model.llm import GraphFormerV2

matplotlib.use("TkAgg")


class App:
    def __init__(self, root, data, videoPath="./video.mp4", graphPath="./llm_output_v1c.npy", updateInterval=20):
        self.data: RawSensorData = data
        self.model = GraphFormerV2.TestModel(18, 1, 6)
        self.model.eval()
        self.modelLoaded = False
        self.root = root
        self.root.title("Wheeled Robot Fault Diagnosis GUI")
        self.root.geometry("1600x900")
        self.videoPath = videoPath
        self.graph = numpy.load(graphPath)
        self.updateInterval = updateInterval
        self.realStartTime = time.time()
        self.customStartTime = time.mktime(time.strptime("2025-06-18 16:03:28", "%Y-%m-%d %H:%M:%S"))
        self.segment = None

        self.windowSize = 128
        self.curIdx = 0
        self.startTime = None
        self.videoStartTime = None
        self.sensorSamplingRate = 100
        self.lastPearsonIdx = -1
        self.isPlayingVideo = False
        self.started = False

        self.frameLeft = None
        self.frameCenter = None
        self.frameRight = None
        self.frameSensors = None
        self.figures = []
        self.canvases = []

        self.labelSystemName = None
        self.labelTimeTitle = None
        self.labelTime = None
        self.labelModelTitle = None
        self.modelPathVar = None
        self.entryModelPath = None
        self.btnChoose = None
        self.btnStart = None
        self.labelDiagnostic = None
        self.labelLog = None

        self.pearsonCanvas = None
        self.pearsonAx = None
        self.pearsonFig = None
        self.pearsonBar = None
        self.labelLogo = None
        self.imgLogo = None
        self.imgArrow = None
        self.labelArrowTop = None
        self.labelArrowBottom = None
        self.fusionGraphCanvas = None
        self.fusionAx = None
        self.fusionFig = None
        self.fusionBar = None

        self.videoCap = None
        self.videoCanvas = None

        self.initLayout()
        self.updateTime()

    def initLayout(self):
        # Frames
        self.frameLeft = tk.Frame(self.root, width=400, height=900)
        self.frameLeft.pack(side=tk.LEFT, fill=tk.Y)

        self.frameCenter = tk.Frame(self.root)
        self.frameCenter.pack(side=tk.LEFT, expand=True, fill=tk.BOTH)

        self.frameRight = tk.Frame(self.root, width=300, height=900)
        self.frameRight.pack(side=tk.RIGHT, fill=tk.Y)

        # Left frame components
        self.labelSystemName = tk.Label(self.frameLeft, text="Wheeled Robot Real-time \nMonitoring System", font=("Helvetica", 20, "bold"))
        self.labelSystemName.pack(pady=20)
        self.labelTimeTitle = tk.Label(self.frameLeft, text="Current Time:", font=("Helvetica", 16, "bold"))
        self.labelTimeTitle.pack(pady=5)
        self.labelTime = tk.Label(self.frameLeft, text="", font=("Helvetica", 14))
        self.labelTime.pack(pady=20)
        self.labelModelTitle = tk.Label(self.frameLeft, text="Current Model:", font=("Helvetica", 16, "bold"))
        self.labelModelTitle.pack(pady=5)
        self.modelPathVar = tk.StringVar()
        self.entryModelPath = tk.Entry(self.frameLeft, textvariable=self.modelPathVar, width=35, font=("Helvetica", 12))
        self.entryModelPath.pack(pady=10)
        self.modelPathVar.set("No model selected.")
        self.btnChoose = tk.Button(self.frameLeft, text="Choose Model (.pkl)", command=self.chooseFile, font=("Helvetica", 14), width=20, height=2)
        self.btnChoose.pack(pady=10)
        self.btnStart = tk.Button(self.frameLeft, text="Start Diagnosis", command=self.clickStart, font=("Helvetica", 14), width=20, height=2)
        self.btnStart.pack(pady=10)
        self.labelDiagnostic = tk.Label(self.frameLeft, text="Fault Diagnosis Info:", font=("Helvetica", 16))
        self.labelDiagnostic.pack(pady=10)

        self.labelLog = tk.Text(self.frameLeft, height=20, width=35, font=("Helvetica", 12))
        self.labelLog.pack(pady=5)
        self.labelLog.insert(tk.END, "Diagnosis results will appear here...")

        # Center frame components
        self.frameSensors = tk.Frame(self.frameCenter)
        self.frameSensors.pack(side=tk.TOP, expand=True, fill=tk.BOTH)

        for i in range(4):
            fig = Figure(figsize=(4.5, 2))
            ax = fig.add_subplot(111)
            ax.set_title(f"Sensor {i + 1} Waveform")
            ax.set_xlim(0, 128)
            ax.set_ylim(-1, 1)
            ax.set_xticks(numpy.arange(0, 129, 32))
            ax.set_yticks(numpy.arange(-1, 1.1, 0.5))
            canvas = FigureCanvasTkAgg(fig, master=self.frameSensors)
            canvas.get_tk_widget().grid(row=i // 2, column=i % 2, padx=5, pady=5, sticky="nsew")
            self.figures.append(fig)
            self.canvases.append(canvas)

        self.videoCanvas = tk.Canvas(self.frameCenter, width=856, height=480)
        self.videoCanvas.pack(side=tk.BOTTOM, pady=10, anchor='center')
        self.videoCap = cv2.VideoCapture(self.videoPath)  # , cv2.CAP_FFMPEG
        self.preloadVideoFrame(27.6)

        # Right frame components
        self.pearsonFig = Figure(figsize=(3, 2.5))
        self.pearsonAx = self.pearsonFig.add_subplot(111)
        self.pearsonAx.set_title("Pearson Coefficient")
        self.pearsonCanvas = FigureCanvasTkAgg(self.pearsonFig, master=self.frameRight)
        self.pearsonCanvas.get_tk_widget().pack(pady=10)
        self.pearsonAx.set_xticks([])
        self.pearsonAx.set_yticks([])
        self.pearsonAx.set_xlabel("Sensors", fontsize=10)
        self.pearsonAx.set_ylabel("Sensors", fontsize=10)

        arrow_img = PIL.Image.open("./down_arrow.png")
        arrow_img = arrow_img.resize((100, 100))
        self.imgArrow = PIL.ImageTk.PhotoImage(arrow_img)

        self.labelArrowTop = tk.Label(self.frameRight, image=self.imgArrow)
        self.labelArrowTop.pack(pady=5)

        img = PIL.Image.open("./logo.png")
        img = img.resize((100, 100))
        self.imgLogo = PIL.ImageTk.PhotoImage(img)
        self.labelLogo = tk.Label(self.frameRight, image=self.imgLogo)
        self.labelLogo.pack(pady=10)

        self.labelArrowBottom = tk.Label(self.frameRight, image=self.imgArrow)
        self.labelArrowBottom.pack(pady=5)

        self.fusionFig = Figure(figsize=(3, 2.5))
        self.fusionAx = self.fusionFig.add_subplot(111)
        self.fusionAx.set_title("Fusion graph")
        self.fusionGraphCanvas = FigureCanvasTkAgg(self.fusionFig, master=self.frameRight)
        self.fusionGraphCanvas.get_tk_widget().pack(pady=10)
        self.fusionAx.set_xticks([])
        self.fusionAx.set_yticks([])
        self.fusionAx.set_xlabel("Sensors", fontsize=10)
        self.fusionAx.set_ylabel("Sensors", fontsize=10)

    def updateTime(self):
        elapsed = time.time() - self.realStartTime
        displayTimestamp = self.customStartTime + elapsed
        displayTimeStr = time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(displayTimestamp))
        self.labelTime.config(text=displayTimeStr)
        self.root.after(1000, self.updateTime)

    def chooseFile(self):
        path = tk.filedialog.askopenfilename(filetypes=[("Pickle files", "*.pkl")])
        if path:
            try:
                self.model.load_state_dict(torch.load(path))
                self.model.cuda()
                msg = f"\nModel loaded successfully from: {path}"
                self.modelLoaded = True
                self.modelPathVar.set(path)
            except Exception as e:
                self.modelLoaded = False
                msg = f"\nFailed to load model: {e}"

            self.labelLog.insert(tk.END, msg)

    def clickStart(self):
        if self.data is None:
            print("No data loaded!")
            self.labelLog.insert(tk.END, "\nNo data loaded! Please load data first.")
            return

        if not self.modelLoaded:
            self.labelLog.insert(tk.END, "\nNo model loaded! Please load a model first.")
            self.labelLog.see(tk.END)
            return

        if self.started:
            print("Already started.")
            return

        self.labelLog.insert(tk.END, "\nSystem Starting...")

        self.startTime = time.time()
        self.videoStartTime = time.time() - 27.6
        self.curIdx = 0
        self.started = True
        self.isPlayingVideo = True
        self.updatePlot()
        self.updateVideo()

    def preloadVideoFrame(self, seconds):
        reader = imageio.get_reader(self.videoPath, 'ffmpeg')
        meta = reader.get_meta_data()
        fps = meta['fps']
        frame_index = int(seconds * fps)

        try:
            frame = reader.get_data(frame_index)
            img = PIL.Image.fromarray(frame)
            img = img.resize((856, 480))
            imgtk = PIL.ImageTk.PhotoImage(image=img)
            self.updateVideoImg(imgtk)
        except IndexError:
            print(f"Cannot preload video frame at {seconds}s")

    def updateVideo(self):
        def video_loop():
            reader = imageio.get_reader(self.videoPath, 'ffmpeg')
            meta = reader.get_meta_data()
            fps = meta['fps']
            duration = meta['duration']  # total duration in seconds

            while self.isPlayingVideo:
                elapsed = time.time() - self.videoStartTime

                if elapsed >= duration:
                    self.videoStartTime = time.time()  # restart
                    elapsed = 0

                frame_index = int(elapsed * fps)

                try:
                    frame = reader.get_data(frame_index)
                    img = PIL.Image.fromarray(frame)
                    img = img.resize((856, 480))
                    imgtk = PIL.ImageTk.PhotoImage(image=img)
                    self.videoCanvas.after(0, self.updateVideoImg, imgtk)

                except IndexError:
                    pass

                time.sleep(self.updateInterval / 1000.0)

        threading.Thread(target=video_loop, daemon=True).start()

    def updateVideoImg(self, imgtk):
        self.videoCanvas.create_image(0, 0, anchor=tk.NW, image=imgtk)
        self.videoCanvas.imgLogo = imgtk

    def updatePlot(self):
        if self.data is None or self.startTime is None:
            return

        elapsedTime = time.time() - self.startTime
        self.curIdx = int(elapsedTime * self.sensorSamplingRate)

        self.plotSensor(self.figures[0].axes[0], channels=range(0, 4),
                        title="Velocity Signal Status", legends=["v1", "v2", "v3", "v4"])
        self.plotSensor(self.figures[1].axes[0], channels=range(4, 8),
                        title="Voltage Signal Status", legends=["u1", "u2", "u3", "u4"])
        self.plotSensor(self.figures[2].axes[0], channels=range(8, 12),
                        title="Current Signal Status", legends=["i1", "i2", "i3", "i4"])
        self.plotSensor(self.figures[3].axes[0], channels=range(12, 18),
                        title="IMU Signal Status", legends=["ax", "ay", "az", "wx", "wy", "wz"])

        currentSegment = self.curIdx // self.windowSize
        if (currentSegment != self.lastPearsonIdx) and (self.curIdx >= self.windowSize):
            start = currentSegment * self.windowSize
            end = start + self.windowSize
            end = min(end, self.data.getLength())
            self.segment = self.data.data[:, start:end]
            matrix = pearson(self.segment)
            self.plotPearson(matrix)
            self.lastPearsonIdx = currentSegment
            self.root.after(500, lambda idx=currentSegment: self.plotFusionGraph(idx))

        self.root.after(self.updateInterval, self.updatePlot)

    def plotSensor(self, ax, channels, title, legends):
        ax.clear()
        ax.set_title(title)
        ax.set_xlim(0, 128)
        ax.set_ylim(-1, 1)
        ax.set_xticks(numpy.arange(0, 129, 32))
        ax.set_yticks(numpy.arange(-1, 1.1, 0.5))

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

        ax.axvline(x=curPosInWindow, color="b", linestyle="-", linewidth=1)  # linestyle=":"
        ax.legend(loc="upper right")

        canvas = self.canvases[self.figures.index(ax.figure)]
        canvas.draw()

    def plotPearson(self, matrix):
        self.pearsonAx.clear()
        self.pearsonAx.set_title("Pearson Coefficient")

        if hasattr(self, "pearsonBar") and self.pearsonBar is not None:
            self.pearsonBar.remove()

        self.pearsonAx.set_xticks([])
        self.pearsonAx.set_yticks([])
        self.pearsonAx.set_xlabel("Sensors", fontsize=10)
        self.pearsonAx.set_ylabel("Sensors", fontsize=10)

        cax = self.pearsonAx.imshow(matrix, vmin=-1, vmax=1, cmap="bwr")
        self.pearsonBar = self.pearsonFig.colorbar(cax, ax=self.pearsonAx)

        self.pearsonCanvas.draw()

    def plotFusionGraph(self, index):
        if index < self.graph.shape[0]:
            fusion_matrix = self.graph[index, :, :]
            self.fusionAx.clear()
            self.fusionAx.set_title("Fusion Graph")
            if hasattr(self, "fusionBar") and self.fusionBar is not None:
                self.fusionBar.remove()

            self.fusionAx.set_xticks([])
            self.fusionAx.set_yticks([])
            self.fusionAx.set_xlabel("Sensors", fontsize=10)
            self.fusionAx.set_ylabel("Sensors", fontsize=10)
            cax = self.fusionAx.imshow(fusion_matrix, vmin=0, vmax=1, cmap="Blues")
            self.fusionBar = self.fusionFig.colorbar(cax, ax=self.fusionAx)
            self.fusionGraphCanvas.draw()
            self.root.after(100, self.plotDiagnosis())

        else:
            print(f"Fusion index {index} out of range.")

    def plotDiagnosis(self):
        input_tensor = torch.tensor(self.segment, dtype=torch.float32).unsqueeze(0).cuda()
        graph = torch.ones([1, 18, 18]).cuda()  # torch.eye(18).unsqueeze(0).cuda()
        try:
            with torch.no_grad():
                output = self.model(input_tensor, graph)
                probs = torch.nn.functional.softmax(output, dim=1)
                confidence, predicted_label = torch.max(probs, dim=1)
                if predicted_label.item() == 0:
                    txt = f"\nCurrent health status: no faults, confidence level: {confidence.item():.4f}"
                else:
                    txt = f"\nCurrent health status: roller missing, confidence level: {confidence.item():.4f}"
                self.labelLog.insert(tk.END, txt)
            self.labelLog.see(tk.END)
        except Exception as e:
            self.labelLog.insert(tk.END, f"\nModel inference failed: {e}")
            self.labelLog.see(tk.END)

    def __del__(self):
        if hasattr(self, 'video_cap') and self.videoCap.isOpened():
            self.videoCap.release()
