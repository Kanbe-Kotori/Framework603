import os
import numpy
import torch
import torch.nn as nn

import _3_processing.dataset.Dataset1D as Dataset1D
import _6_network_analysis.GAN_train_test as GAN
import _7_visualization.WaveformVisualization as wave


def initWeights(m):
    className = m.__class__.__name__
    if className.find("Conv") != -1:
        torch.nn.init.normal_(m.weight.data, 0.0, 0.02)
    elif className.find("BatchNorm1d") != -1:
        torch.nn.init.normal_(m.weight.data, 1.0, 0.02)
        torch.nn.init.constant_(m.bias.data, 0.0)


class Generator(nn.Module):
    """
    Copied from https://github.com/eriklindernoren/PyTorch-GAN,
    then deleted most of the arguments that don't actually need to be manually set every time.
    Although the dataset of the original code is different from the one of this framework,
    number of nodes has not been adjusted.
    Just use it!
    """
    def __init__(self, inputType=10):
        super(Generator, self).__init__()

        self.embLayer = nn.Embedding(inputType, 100)

        self.initSize = 512 // 16
        self.l1 = nn.Sequential(nn.Linear(100, 128 * self.initSize))

        self.conv_blocks = nn.Sequential(
            nn.BatchNorm1d(128),
            nn.Upsample(scale_factor=2),
            nn.Conv1d(128, 128, 3, stride=1, padding=1),
            nn.BatchNorm1d(128, 0.8),
            nn.LeakyReLU(0.2),
            nn.Upsample(scale_factor=2),
            nn.Conv1d(128, 64, 3, stride=1, padding=1),
            nn.BatchNorm1d(64, 0.8),
            nn.LeakyReLU(0.2),
            nn.Upsample(scale_factor=2),
            nn.Conv1d(64, 32, 3, stride=1, padding=1),
            nn.BatchNorm1d(32, 0.8),
            nn.LeakyReLU(0.2),
            nn.Upsample(scale_factor=2),
            nn.Conv1d(32, 16, 3, stride=1, padding=1),
            nn.BatchNorm1d(16, 0.8),
            nn.LeakyReLU(0.2),
            nn.Conv1d(16, 1, 3, stride=1, padding=1),
            nn.Tanh(),
        )

    def forward(self, noise, labels):
        embeddedNoise = torch.mul(self.embLayer(labels), noise)
        out = self.l1(embeddedNoise)
        out = out.view(out.shape[0], 128, self.initSize)
        img = self.conv_blocks(out)
        return img


class Discriminator(nn.Module):
    def __init__(self, outputType=10):
        super(Discriminator, self).__init__()

        def createBlockD(inChannel, outChannel, bn=True):
            """Returns layers of each discriminator block"""
            block = [nn.Conv1d(inChannel, outChannel, 3, 2, 1), nn.LeakyReLU(0.2), nn.Dropout1d(0.25)]
            if bn:
                block.append(nn.BatchNorm1d(outChannel, 0.8))
            return block

        self.conv_blocks = nn.Sequential(
            *createBlockD(1, 16, bn=False),
            *createBlockD(16, 32),
            *createBlockD(32, 64),
            *createBlockD(64, 128),
        )

        ds_size = 512 // 2 ** 4

        self.adv_layer = nn.Sequential(nn.Linear(128 * ds_size, 1), nn.Sigmoid())
        self.aux_layer = nn.Sequential(nn.Linear(128 * ds_size, outputType))

    def forward(self, img):
        out = self.conv_blocks(img)
        out = out.view(out.shape[0], -1)
        validity = self.adv_layer(out)
        label = self.aux_layer(out)

        return validity, label


def train(dataset: Dataset1D.Dataset1D, epochs: int = 100000, inspectionPath: str = '', inspectionInterval: int = 4000,
          modelPath: str = '', modelInterval: int = 20000):
    dataloader = dataset.getLoader(320)

    BCELoss = torch.nn.BCELoss()
    XELoss = torch.nn.CrossEntropyLoss()

    GPU: bool = torch.cuda.is_available()
    generator = Generator()
    discriminator = Discriminator()

    if GPU:
        generator.cuda()
        discriminator.cuda()
        BCELoss.cuda()
        XELoss.cuda()

    generator.apply(initWeights)
    discriminator.apply(initWeights)

    optimizerG = torch.optim.Adam(generator.parameters(), lr=0.0002, betas=(0.5, 0.999))
    optimizerD = torch.optim.Adam(discriminator.parameters(), lr=0.0002, betas=(0.5, 0.999))

    # ----------
    #  Training
    # ----------

    for epoch in range(1, epochs + 1):
        for i, (dataRaw, realLabels) in enumerate(dataloader):
            if GPU:
                (dataRaw, realLabels) = (dataRaw.cuda(), realLabels.cuda())

            batchSize = dataRaw.shape[0]
            valid = torch.ones((batchSize, 1), dtype=torch.float, requires_grad=False).cuda()
            fake = torch.zeros((batchSize, 1), dtype=torch.float, requires_grad=False).cuda()

            # -----------------
            #  Train Generator
            # -----------------

            generator.train()
            optimizerG.zero_grad()

            noise = torch.tensor(numpy.random.normal(0, 1, (batchSize, 100)), dtype=torch.float).cuda()
            fakeLabels = torch.tensor(numpy.random.randint(0, 10, batchSize), dtype=torch.long).cuda()

            dataG = generator(noise, fakeLabels)

            validity, predLabel = discriminator(dataG)
            lossG = 0.5 * (BCELoss(validity, valid) + XELoss(predLabel, fakeLabels))

            lossG.backward()
            optimizerG.step()

            # ---------------------
            #  Train Discriminator
            # ---------------------

            discriminator.train()
            optimizerD.zero_grad()

            predR, clsR = discriminator(dataRaw)
            predF, clsF = discriminator(dataG.detach())

            lossDR = (BCELoss(predR, valid) + XELoss(clsR, realLabels)) / 2
            lossDF = (BCELoss(predF, fake) + XELoss(clsF, fakeLabels)) / 2
            lossD = (lossDR + lossDF) / 2

            pred = numpy.concatenate([clsR.data.cpu().numpy(), clsF.data.cpu().numpy()], axis=0)
            gt = numpy.concatenate([realLabels.data.cpu().numpy(), fakeLabels.data.cpu().numpy()], axis=0)
            clsAcc = numpy.mean(numpy.argmax(pred, axis=1) == gt)

            lossD.backward()
            optimizerD.step()

            if i == 9:
                print(
                    "[Epoch %d/%d] [Batch %d/%d] [D loss: %f, acc: %d%%] [G loss: %f]"
                    % (epoch, epochs, i+1, len(dataloader), lossD.item(), 100 * clsAcc, lossG.item())
                )

            batches_done = epoch * len(dataloader) + i
            if inspectionInterval > 0 and batches_done % inspectionInterval == 0:
                if not os.path.isdir(inspectionPath):
                    os.makedirs(inspectionPath)
                noise = torch.tensor(numpy.random.normal(0, 1, (20, 100)), dtype=torch.float).cuda()
                labels = torch.tensor(numpy.repeat(numpy.array(range(10)), 2), dtype=torch.long).cuda()
                dataG = generator(noise, labels).detach().cpu().numpy()
                numpy.savez(os.path.join(inspectionPath, str(batches_done) + '.npz'), samples=dataG)
                for j in range(20):
                    wave.singleSensor(dataG[j], inspectionPath, '{}_{}.png'.format(batches_done, j))

        if modelInterval > 0 and epoch % modelInterval == 0:
            if not os.path.isdir(modelPath):
                os.makedirs(modelPath)
            fileNameG = 'gen_' + str(epoch) + '.pkl'
            fileNameD = 'dis_' + str(epoch) + '.pkl'
            fullnameG = os.path.join(modelPath, fileNameG)
            fullnameD = os.path.join(modelPath, fileNameD)
            torch.save(generator.state_dict(), fullnameG)
            torch.save(discriminator.state_dict(), fullnameD)

            sample('./result/acgan/model/gen_{}.pkl'.format(epoch), 10, 80, 1, './result/acgan/sample/')

            datas = []
            for fault in range(10):
                path = os.path.join('./result/acgan/sample/', str(fault), '1.npz')
                data = numpy.load(path)['samples']
                datas.append((data, fault))
            genDataset = Dataset1D.NdarrayHandler(datas)
            GAN.execute(testDataset, genDataset)


def sample(localModel: str, faultType: int, batch: int, epoch: int, outputPath: str):
    """
    Generate new samples from a locally saved trained generator model.

    :param localModel: complete filename of the model, INCLUDING the path.
    :param faultType: total number of fault types.
    :param batch: number of new samples generated each run.
    :param epoch: total number of runs, total samples = batch * epoch.
    :param outputPath: output path for new samples.
    :return: nil
    """
    generator = Generator()
    generator.load_state_dict(torch.load(localModel))
    generator.cuda()
    generator.eval()
    for fault in range(faultType):
        fullPath = os.path.join(outputPath, str(fault))
        if not os.path.isdir(fullPath):
            os.makedirs(fullPath)
        for e in range(epoch):
            noise = torch.tensor(numpy.random.normal(0, 1, (batch, 100)), dtype=torch.float).cuda()
            labels = torch.tensor(numpy.array([fault] * batch), dtype=torch.long).cuda()
            outputs = generator(noise, labels).detach().cpu().numpy()
            numpy.savez(os.path.join(fullPath, '{}.npz'.format(epoch)), samples=outputs)


if __name__ == '__main__':
    import _1_dataloading.CWRUDataManager as CWRU
    import _2_preprocessing.Normalization as N
    import _2_preprocessing.MovingWindow as MW

    fullData = [CWRU.serializeDE(cwru) for cwru in CWRU.general12kSet(load=1)]
    normalizedData = [N.scaleNormAuto(cwru)[0] for cwru in fullData]
    trainData = [MW.fixedNumber(cwru, 512, 320, 0, 0.8) for cwru in normalizedData]
    testData = [MW.fixedNumber(cwru, 512, 80, 0.8, 1) for cwru in normalizedData]

    trainDataset = Dataset1D.WSDHandler(trainData)
    testDataset = Dataset1D.WSDHandler(testData)

    train(trainDataset, epochs=10000, inspectionPath='./result/acgan/inspection', inspectionInterval=5000,
          modelPath='./result/acgan/model/', modelInterval=1000)

    sample('./result/acgan/model/gen_10000.pkl', 10, 80, 1, './result/acgan/sample/')

    # datas = []
    # for fault in range(10):
    #     path = os.path.join('./result/acgan/sample/', str(fault), '1.npz')
    #     data = numpy.load(path)['samples']
    #     datas.append((data, fault))
    # genDataset = Dataset1D.NdarrayHandler(datas)
    # GAN.execute(testDataset, genDataset)
