import os

import numpy
import torch
import torch.nn as nn

from _3_processing.dataset import Dataset1D
from _4_model.diffusion import GenDataset
from _7_visualization import WaveformVisualization as Wave


class MSFFBlock(nn.Module):
    def __init__(self, inChannel, hiddenChannel, outChannel, pooling=2):
        super(MSFFBlock, self).__init__()

        self.conv1 = nn.Conv1d(inChannel, hiddenChannel, 3, padding=1)
        self.conv2 = nn.Conv1d(hiddenChannel, hiddenChannel, 3, padding=1)
        self.conv3 = nn.Conv1d(hiddenChannel, hiddenChannel, 3, padding=1)

        self.fusion_conv = nn.Sequential(
            nn.Conv1d(hiddenChannel * 3, outChannel, 1),
            nn.BatchNorm1d(outChannel),
            nn.ReLU(),
            nn.MaxPool1d(pooling)
        )

    def forward(self, x):
        F1 = self.conv1(x)
        F2 = self.conv2(F1)
        F3 = self.conv3(F2)

        F_concat = torch.cat([F1, F2, F3], dim=1)
        F_fused = self.fusion_conv(F_concat)
        return F_fused


class MSDFBlock(nn.Module):
    def __init__(self, inChannel1, inChannel2, stride=2):
        super(MSDFBlock, self).__init__()

        self.conv = nn.Sequential(
            nn.Conv1d(inChannel1, inChannel2, stride, stride),
            nn.BatchNorm1d(inChannel2),
            nn.ReLU()
        )

    def forward(self, feature1, feature2):
        feature1 = self.conv(feature1)
        return torch.cat([feature1, feature2], dim=1)


class Generator(nn.Module):
    def __init__(self, noiseDim=128, outChannel=18, outLen=128):
        super(Generator, self).__init__()
        self.fc = nn.Linear(noiseDim, 256 * (outLen // 16))
        self.conv = nn.Sequential(
            nn.Upsample(scale_factor=2),
            nn.Conv1d(256, 128, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm1d(128),
            nn.ReLU(),
            nn.Upsample(scale_factor=2),
            nn.Conv1d(128, 64, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm1d(64),
            nn.ReLU(),
            nn.Upsample(scale_factor=2),
            nn.Conv1d(64, 32, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm1d(32),
            nn.ReLU(),
            nn.Upsample(scale_factor=2),
            nn.Conv1d(32, outChannel, kernel_size=3, stride=1, padding=1),
            nn.Tanh()
        )

    def forward(self, x):
        x = self.fc(x)
        x = x.view(x.size(0), 256, -1)
        x = self.conv(x)
        # x = torch.clamp(x, -1, 1)
        return x


class Discriminator(nn.Module):
    def __init__(self):
        super(Discriminator, self).__init__()

        self.initial_block = nn.Sequential(
            nn.Conv1d(18, 32, kernel_size=3, padding=1),
            nn.BatchNorm1d(32),
            nn.ReLU()
        )

        self.msff1 = MSFFBlock(32, 32, 64)
        self.msff2 = MSFFBlock(64, 64, 128)
        self.msff3 = MSFFBlock(128, 128, 256)

        self.msdf1 = MSDFBlock(64, 128)
        self.msdf2 = MSDFBlock(256, 256)

        self.final_block = nn.Sequential(
            nn.Conv1d(512, 128, kernel_size=3, padding=1),
            nn.BatchNorm1d(128),
            nn.ReLU(),
            nn.Flatten()
        )

        self.fc = nn.Linear(128 * 16, 1)

    def forward(self, x):
        x = self.initial_block(x)

        F1 = self.msff1(x)
        F2 = self.msff2(F1)
        F3 = self.msff3(F2)

        D1 = self.msdf1(F1, F2)
        D2 = self.msdf2(D1, F3)
        D3 = self.final_block(D2)

        return self.fc(D3)


class Recon(nn.Module):
    def __init__(self, noiseDim=128):
        super(Recon, self).__init__()
        self.conv = nn.Sequential(
            nn.Conv1d(18, 32, kernel_size=4, stride=2, padding=1),
            nn.BatchNorm1d(32),
            nn.ReLU(),
            nn.Conv1d(32, 64, kernel_size=4, stride=2, padding=1),
            nn.BatchNorm1d(64),
            nn.ReLU(),
            nn.Conv1d(64, 128, kernel_size=4, stride=2, padding=1),
            nn.BatchNorm1d(128),
            nn.ReLU(),
            nn.Flatten(),
            nn.Linear(128*16, noiseDim)
        )

    def forward(self, x):
        return self.conv(x)


def train(dataset: Dataset1D.Dataset1D, epochs: int = 100000, inspectionPath: str = '', inspectionInterval: int = 4000,
          modelPath: str = '', modelInterval: int = 20000):
    dataLoader = dataset.getLoader(50)
    lambda_gp = 10

    GPU: bool = torch.cuda.is_available()
    generator = Generator()
    discriminator = Discriminator()
    recon = Recon()
    mseLoss = nn.MSELoss()

    if GPU:
        generator.cuda()
        discriminator.cuda()
        recon.cuda()
        mseLoss.cuda()

    optimizer_G = torch.optim.Adam(generator.parameters(), lr=0.0002, betas=(0.5, 0.999))
    optimizer_D = torch.optim.Adam(discriminator.parameters(), lr=0.0002, betas=(0.5, 0.999))
    optimizer_R = torch.optim.Adam(recon.parameters(), lr=0.0002, betas=(0.5, 0.999))

    def computeGP(D, real_samples, fake_samples):
        alpha = torch.rand(real_samples.size(0), 1, 1).cuda()
        interpolates = (alpha * real_samples + ((1 - alpha) * fake_samples)).requires_grad_(True)
        d_interpolates = D(interpolates)
        fake = torch.ones(real_samples.size(0), 1, requires_grad=False).cuda()
        gradients = torch.autograd.grad(
            outputs=d_interpolates,
            inputs=interpolates,
            grad_outputs=fake,
            create_graph=True,
            retain_graph=True,
            only_inputs=True,
        )[0]
        gradients = gradients.view(gradients.size(0), -1)
        gp = ((gradients.norm(2, dim=1) - 1) ** 2).mean()
        return gp

    # ----------
    #  Training
    # ----------

    batches_done = 0
    for epoch in range(1, epochs + 1):
        for i, (dataR, label) in enumerate(dataLoader):
            if GPU:
                (dataR, label) = (dataR.cuda(), label.cuda())

            z = torch.randn(dataR.shape[0], 128).cuda()
            # ---------------------
            #  Train Discriminator
            # ---------------------
            if i % 5 == 0:
                discriminator.train()
                optimizer_D.zero_grad()

                dataG = generator(z)

                predR = discriminator(dataR)
                predG = discriminator(dataG)
                lossDW = -torch.mean(predR) + torch.mean(predG)
                lossGP = lambda_gp * computeGP(discriminator, dataR.data, dataG.data)
                lossD = lossDW + lossGP

                lossD.backward()
                optimizer_D.step()

            # -----------------
            #  Train Generator
            # -----------------
            if i % 1 == 0:
                generator.train()
                recon.train()
                optimizer_G.zero_grad()
                optimizer_R.zero_grad()

                dataG = generator(z)
                predG = discriminator(dataG)
                lossG = -torch.mean(predG)
                reconZ = recon(dataG)
                lossR = mseLoss(z, reconZ)
                (lossG+lossR).backward()
                optimizer_G.step()
                optimizer_R.step()
                if inspectionInterval > 0 and batches_done % inspectionInterval == 0:
                    dataG = dataG.detach().cpu().numpy()
                    for k in range(5):
                        fileName = '{}_{}.png'.format(batches_done // 10, k)
                        Wave.multiSensor(dataG[k, :, :], inspectionPath, fileName)
                batches_done += 1

            if i == 0 and epoch % 5 == 0:
                print(
                    "[Epoch %d/%d] [D loss: %.3f+%.3f] [G loss: %.3f+%.3f]"
                    % (epoch, epochs, lossDW.item(), lossGP.item() * lambda_gp, lossG.item(), lossR.item())
                )

        if modelInterval > 0 and epoch % modelInterval == 0:
            if not os.path.isdir(modelPath):
                os.makedirs(modelPath)
            fileNameG = 'gen_' + str(epoch) + '.pkl'
            fileNameD = 'dis_' + str(epoch) + '.pkl'
            fileNameR = 'rec_' + str(epoch) + '.pkl'
            fullnameG = os.path.join(modelPath, fileNameG)
            fullnameD = os.path.join(modelPath, fileNameD)
            fullnameR = os.path.join(modelPath, fileNameR)
            torch.save(generator.state_dict(), fullnameG)
            torch.save(discriminator.state_dict(), fullnameD)
            torch.save(recon.state_dict(), fullnameR)


def sample(localModel: str, batch: int, epoch: int, outputPath: str):
    if not os.path.isdir(outputPath):
        os.makedirs(outputPath)
    fullPath = os.path.join(outputPath, 'samples.npy')
    generator = Generator()
    generator.load_state_dict(torch.load(localModel))
    generator.eval()
    outputs = []
    for e in range(epoch):
        z = torch.randn(batch, 128)
        outputs.append(generator(z).detach().numpy())
    outputs = numpy.concatenate(outputs, axis=0)
    numpy.save(fullPath, outputs)


if __name__ == '__main__':
    trainData, evalData, testData = GenDataset.genWR2023DatasetRand()
    for singleFaultData in trainData:
        faultType = singleFaultData.label
        if faultType == 0:
            continue
        dataset = Dataset1D.SDHandler([singleFaultData])

        epoch = 10000
        train(dataset, epochs=epoch, inspectionPath='./result/dmsffgan/inspection/' + str(faultType),
              inspectionInterval=5000, modelPath='./result/dmsffgan/model/' + str(faultType), modelInterval=2000)

        sample(localModel='./result/dmsffgan/model/{}/gen_{}.pkl'.format(faultType, epoch), batch=50, epoch=10,
               outputPath='./result/dmsffgan/sample/{}'.format(faultType))

