import os
import datetime

import numpy
import torch
from tqdm import tqdm

import _1_dataloading.WR2021DataManager as WR2021
import _2_preprocessing.Normalization as N
import _2_preprocessing.MovingWindow as MW
import _3_processing.dataset.Dataset1D as Dataset
from _4_model.diffusion import Unet1D, Utils
import _4_model.classifier.multichannel.DBL as DBL
import _6_network_analysis.GAN_train_test as GANTrainTest
import _7_visualization.WaveformVisualization as Wave

GPU: bool = torch.cuda.is_available()
device = torch.device("cuda:0") if GPU else torch.device("cpu")

diffusionSteps = 1000
diffusionBeta1, diffusionBetaT = 1e-4, 0.02
epochs = 4000


def train(_dataloader, _modelDir, startFromMid=None):
    startTime = datetime.datetime.now()
    logFile = open('./logs/{}.txt'.format(startTime.strftime('%Y-%m-%d_%H-%M-%S')), mode='a+')
    logFile.write('start time:' + str(startTime) + '\n')

    # unetModel = Unet1D.UNet(diffusionSteps, 18).to(device)
    unetModel = Unet1D.AttnUNet(diffusionSteps, 128, [1, 2, 3, 4], [2], 2, 0.15).to(device)
    if startFromMid is not None:
        _modelPath = os.path.join(_modelDir, startFromMid)
        unetModel.load_state_dict(torch.load(_modelPath, map_location=device))

    optimizer = torch.optim.AdamW(unetModel.parameters(), lr=1e-4, weight_decay=1e-4)
    cosineScheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, epochs, 0, -1)
    trainer = Utils.GaussianDiffusionTrainer(
        unetModel, diffusionBeta1, diffusionBetaT, diffusionSteps).to(device)

    for epoch in range(1, epochs + 1):
        unetModel.train()
        with tqdm(_dataloader, dynamic_ncols=True) as tqdmDataLoader:
            for images, labels in tqdmDataLoader:
                optimizer.zero_grad()
                x_0 = images.to(device)
                loss = trainer(x_0).sum() / 4000.
                loss.backward()
                torch.nn.utils.clip_grad_norm_(unetModel.parameters(), 1.)
                optimizer.step()
                tqdmDataLoader.set_postfix(ordered_dict={
                    "epoch": epoch,
                    "loss: ": loss.item(),
                    "img shape: ": x_0.shape,
                    "LR": optimizer.state_dict()['param_groups'][0]["lr"]
                })
                logFile.write('epoch {}: loss={}, lr={}'.format(epoch, loss.item(), optimizer.state_dict()['param_groups'][0]["lr"]) + '\n')
        cosineScheduler.step()
        if epoch % 100 == 0:
            with torch.no_grad():
                unetModel.eval()
                sampler = Utils.GaussianDiffusionSampler(unetModel, diffusionBeta1, diffusionBetaT, diffusionSteps).to(device)
                noisyImage = torch.randn(size=[5, 18, 128], device=device)
                sampledImgs = sampler(noisyImage)
                sampledImgs = sampledImgs.cpu().numpy()
                for i, img in enumerate(sampledImgs):
                    Wave.multiSensor(img, "./results/sample/{}".format(faultType), "{}_{}".format(epoch, i))

        if epoch % 1000 == 0:
            fileName = os.path.join(_modelDir, 'ckpt_{}_.pt'.format(epoch))
            torch.save(unetModel.state_dict(), fileName)

    endTime = datetime.datetime.now()
    logFile.write('end time:' + str(endTime) + '\n')
    logFile.write('total time:' + str(endTime - startTime) + '\n')


def sample(_modelPath, sampleNum):
    with torch.no_grad():
        # model = Unet1D.UNet(diffusionSteps, 18).to(device)
        model = Unet1D.AttnUNet(diffusionSteps, 128, [1, 2, 3, 4], [2], 2, 0.15).to(device)
        ckpt = torch.load(_modelPath, map_location=device)
        model.load_state_dict(ckpt)
        print("model load weight done.")
        model.eval()

        sampler = Utils.GaussianDiffusionSampler(model, diffusionBeta1, diffusionBetaT, diffusionSteps).to(device)
        noise = torch.randn([sampleNum, 18, 128]).to(device)
        sampledResults = sampler(noise)
        return sampledResults.cpu().numpy()


if __name__ == '__main__':
    realSamples = [] * 5
    genSamples = [] * 5

    for faultType in range(1, 6):
        fullData = [WR2021.serialize(data) for data in WR2021.labeledFault(faultType)]
        normalizedData, _, _ = N.rangeNormAll(fullData, -1, 1)
        realSample = [MW.noOverLap(nData, 128) for nData in normalizedData]
        dataset = Dataset.SDHandler(realSample)
        dataloader = dataset.getLoader(10)

        modelDir = "./results/model/{}".format(faultType)
        sampleDir = "./results/sample/{}".format(faultType)
        if not os.path.exists(modelDir):
            os.makedirs(modelDir)
        if not os.path.exists(sampleDir):
            os.makedirs(sampleDir)

        train(dataloader, modelDir)

        samplePath = os.path.join(sampleDir, 'samples.npy')
        modelPath = os.path.join(modelDir, 'ckpt_{}_.pt'.format(epochs))
        genSample = sample(modelPath, 400)
        numpy.save(samplePath, genSample)
        # OR
        # genSample = numpy.load(samplePath)

        genSamples.append(genSample)
        realSampleData = numpy.stack(realSample[0].data)
        realSamples.append(realSampleData)

    realSamples = [(r, i) for i, r in enumerate(realSamples)]
    genSamples = [(g, i) for i, g in enumerate(genSamples)]
    realDataset = Dataset.NdarrayHandler(realSamples)
    genDataset = Dataset.NdarrayHandler(genSamples)

    ganTrain = GANTrainTest.trainAndTest(genDataset, realDataset, DBL.CWCNN(), 300)
    ganTest = GANTrainTest.trainAndTest(realDataset, genDataset, DBL.CWCNN(), 300)
    print('gan train: {:.2f}, gan test: {:.2f}'.format(100*ganTrain, 100*ganTest))
