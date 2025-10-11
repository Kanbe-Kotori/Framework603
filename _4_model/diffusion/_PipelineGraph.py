import os
import numpy
import datetime
import torch
from tqdm import tqdm

import _1_dataloading.WR2021DataManager as WR2021
import _2_preprocessing.GraphUtils as G
import _3_processing.dataset.Dataset1D as Dataset
import _4_model.classifier.multichannel.DBL as DBL
from _4_model.diffusion import GraphModels, Utils, SGDiff_Noise, GenDataset
import _5_sample_analysis.DTW as DTW
import _6_network_analysis.GAN_train_test as GANTrainTest
import _6_network_analysis.Accuracy as Acc
import _7_visualization.WaveformVisualization as Wave

GPU: bool = torch.cuda.is_available()
device = torch.device("cuda:0") if GPU else torch.device("cpu")

diffusionSteps = 1000
diffusionBeta1, diffusionBetaT = 1e-4, 0.02
epochs = 4000


def train(_matrix, _dataloader, _modelDir, startFromMid=None):
    startTime = datetime.datetime.now()
    logFile = open('./logs/log_{}.txt'.format(startTime.strftime('%Y-%m-%d_%H-%M-%S')), mode='a+')
    logFile.write('start time:' + str(startTime) + '\n')

    # unetModel = GraphModels.GAE(diffusionSteps, _matrix).to(device)
    unetModel = SGDiff_Noise.GSAttnUNet(diffusionSteps, _matrix).to(device)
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
        if epoch % 1000 == 0:
            with torch.no_grad():
                unetModel.eval()
                sampler = Utils.GaussianDiffusionSampler(unetModel, diffusionBeta1, diffusionBetaT, diffusionSteps).to(device)
                noisyImage = torch.randn(size=[5, 18, 128], device=device)
                sampledImgs = sampler(noisyImage)
                sampledImgs = sampledImgs.cpu().numpy()
                for i, img in enumerate(sampledImgs):
                    Wave.multiSensor(img, "./results/sample/{}".format(faultType), "{}_{}".format(epoch, i))

        if epoch % 2000 == 0:
            fileName = os.path.join(_modelDir, 'ckpt_{}_.pt'.format(epoch))
            torch.save(unetModel.state_dict(), fileName)

    endTime = datetime.datetime.now()
    logFile.write('end time:' + str(endTime) + '\n')
    logFile.write('total time:' + str(endTime - startTime) + '\n')


def sample(_matrix, _modelPath, sampleNum):
    with torch.no_grad():
        # model = GraphModels.GAE(diffusionSteps, _matrix).to(device)
        model = SGDiff_Noise.GSAttnUNet(diffusionSteps, _matrix).to(device)
        ckpt = torch.load(_modelPath, map_location=device)
        model.load_state_dict(ckpt)
        print("model load weight done.")
        model.eval()

        sampler = Utils.GaussianDiffusionSampler(model, diffusionBeta1, diffusionBetaT, diffusionSteps).to(device)
        noise = torch.randn([sampleNum, 18, 128]).to(device)
        sampledResults = sampler(noise)
        return sampledResults.cpu().numpy()


if __name__ == '__main__':
    trainData, evalData, testData = GenDataset.genWR2023DatasetRand()
    adjMatrix = G.degreeNorm(WR2021.getAdjMatrix())

    for singleFaultData in trainData:
        faultType = singleFaultData.label
        if faultType == 0:
            continue
        dataset = Dataset.SDHandler([singleFaultData])
        dataloader = dataset.getLoader(50)

        modelDir = "./results/model/{}".format(faultType)
        sampleDir = "./results/sample/{}".format(faultType)
        if not os.path.exists(modelDir):
            os.makedirs(modelDir)
        if not os.path.exists(sampleDir):
            os.makedirs(sampleDir)

        # for i, img in enumerate(singleFaultSample.data):
        #     Wave.multiSensor(img, sampleDir, "{}".format(i))

        # train(adjMatrix, dataloader, modelDir)
        # samplePath = os.path.join(sampleDir, 'samples.npy')
        # modelPath = os.path.join(modelDir, 'ckpt_{}_.pt'.format(epochs))
        # genSample = sample(adjMatrix, modelPath, 500)
        # numpy.save(samplePath, genSample)

    # GAN train / GAN test
    genSamples = []
    for faultType in range(1, 8):
        sampleDir = "./results/sample/{}".format(faultType)
        samplePath = os.path.join(sampleDir, 'samples.npy')
        genSample = numpy.load(samplePath)
        genSamples.append((genSample[:500], faultType))
    genDataset = Dataset.NDArrayHandler(genSamples)
    realDataset = Dataset.SDHandler(evalData)
    GANTrainTest.execute(genDataset, realDataset, DBL.CWCNN, 300)

    # fill
    baseDataset = []
    for d in trainData:
        if d.label == 0:
            baseDataset.append((numpy.array(d.data), 0))
    for d in evalData:
        baseDataset.append((numpy.array(d.data[:5]), d.label))
    baseDataset = Dataset.NDArrayHandler(baseDataset)

    for fillCount in [5, 15, 20, 45, 95, 245, 495]:  # [5, 15, 20, 45, 95, 245, 495]
        acc = []
        for times in range(10):
            genSamples = []
            for faultType in range(1, 8):
                sampleDir = "./results/sample/{}".format(faultType)
                samplePath = os.path.join(sampleDir, 'samples.npy')
                genSample = numpy.load(samplePath)
                numpy.random.shuffle(genSample)
                genSamples.append((genSample[:fillCount], faultType))
            # for singleFaultData in trainData:
            #     faultType = singleFaultData.label
            #     if faultType == 0:
            #         continue
            #     genSamples.append((numpy.array(singleFaultData.data[:fillCount]), faultType))
            genDataset = Dataset.NDArrayHandler(genSamples)
            fullDataset = Dataset.merge(baseDataset, genDataset)
            testDataset = Dataset.SDHandler(testData)

            singleAcc, _ = Acc.execute(fullDataset, testDataset, DBL.CWCNN(), 300)
            print(singleAcc)
            acc.append(singleAcc)
        print('fillCount {} result: {:.2f}'.format(fillCount, 100 * numpy.mean(acc)))

    # similarity
    for faultType in range(1, 8):
        sampleDir = "./results/sample/{}".format(faultType)
        samplePath = os.path.join(sampleDir, 'samples.npy')
        genSample = numpy.load(samplePath)
        realSample = next((x for x in evalData if x.label == faultType), None)
        realSample = numpy.array(realSample.data)
        print(DTW.compute(genSample, realSample))
