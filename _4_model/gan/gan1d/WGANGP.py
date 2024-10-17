import os
import numpy
import torch
import torch.nn as nn

from _3_processing.dataset import Dataset1D
from _4_model.diffusion import GenDataset
import _7_visualization.WaveformVisualization as Wave


class Generator1(nn.Module):
    def __init__(self, noiseDim=100, outChannel=18, outLen=128):
        super(Generator1, self).__init__()
        self.fc = nn.Linear(noiseDim, 256 * (outLen // 16))
        self.convT = nn.Sequential(
            nn.ConvTranspose1d(256, 128, kernel_size=4, stride=2, padding=1),
            nn.BatchNorm1d(128),
            nn.ReLU(),
            nn.ConvTranspose1d(128, 64, kernel_size=4, stride=2, padding=1),
            nn.BatchNorm1d(64),
            nn.ReLU(),
            nn.ConvTranspose1d(64, 32, kernel_size=4, stride=2, padding=1),
            nn.BatchNorm1d(32),
            nn.ReLU(),
            nn.ConvTranspose1d(32, outChannel, kernel_size=4, stride=2, padding=1),
            nn.Tanh()
        )

    def forward(self, x):
        x = self.fc(x)
        x = x.view(x.size(0), 256, -1)
        x = self.convT(x)
        return torch.clamp(x, -1, 1)


class Generator2(nn.Module):
    def __init__(self, noise_dim=100, out_channels=18, out_length=128):
        super(Generator2, self).__init__()
        self.fc = nn.Linear(noise_dim, 256 * (out_length // 16))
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
            nn.Conv1d(32, out_channels, kernel_size=3, stride=1, padding=1),
            # nn.Tanh()
        )

    def forward(self, x):
        x = self.fc(x).view(x.size(0), 256, -1)
        x = self.conv(x)
        return torch.clamp(x, -1, 1)


class Discriminator(nn.Module):
    def __init__(self, in_channels=18):
        super(Discriminator, self).__init__()
        self.conv = nn.Sequential(
            nn.Conv1d(in_channels, 32, kernel_size=4, stride=2, padding=1),
            nn.LeakyReLU(0.2),
            nn.Conv1d(32, 64, kernel_size=4, stride=2, padding=1),
            nn.LayerNorm([64, 32]),
            nn.LeakyReLU(0.2),
            nn.Conv1d(64, 128, kernel_size=4, stride=2, padding=1),
            nn.LayerNorm([128, 16]),
            nn.LeakyReLU(0.2),
            nn.Conv1d(128, 256, kernel_size=4, stride=2, padding=1),
            nn.LayerNorm([256, 8]),
            nn.LeakyReLU(0.2),
        )
        self.fc = nn.Linear(256 * 8, 1)

    def forward(self, x):
        x = self.conv(x)
        x = x.view(x.size(0), -1)
        return self.fc(x)


def train(dataset: Dataset1D.Dataset1D, epochs: int = 100000, inspectionPath: str = '', inspectionInterval: int = 4000,
          modelPath: str = '', modelInterval: int = 20000):
    dataLoader = dataset.getLoader(50)
    lambda_gp = 10

    GPU: bool = torch.cuda.is_available()
    generator = Generator2()
    discriminator = Discriminator()

    if GPU:
        generator.cuda()
        discriminator.cuda()

    optimizer_G = torch.optim.Adam(generator.parameters(), lr=0.0002, betas=(0.5, 0.999))
    optimizer_D = torch.optim.Adam(discriminator.parameters(), lr=0.0002, betas=(0.5, 0.999))

    def computeGP(D, real_samples, fake_samples):
        alpha = torch.cuda.FloatTensor(numpy.random.random((real_samples.size(0), 1, 1)))
        interpolates = (alpha * real_samples + ((1 - alpha) * fake_samples)).requires_grad_(True)
        d_interpolates = D(interpolates)
        fake = torch.autograd.Variable(torch.cuda.FloatTensor(real_samples.shape[0], 1).fill_(1.0), requires_grad=False)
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

            z = torch.FloatTensor(numpy.random.normal(0, 1, (dataR.shape[0], 100))).cuda()
            # ---------------------
            #  Train Discriminator
            # ---------------------
            if i % 2 == 0:
                optimizer_D.zero_grad()

                dataG = generator(z)

                predR = discriminator(dataR)
                predG = discriminator(dataG)
                lossDW = -torch.mean(predR) + torch.mean(predG)
                lossGP = lambda_gp * computeGP(discriminator, dataR.data, dataG.data)
                lossD = lossDW + lossGP

                lossD.backward()
                optimizer_D.step()

                optimizer_G.zero_grad()

            # -----------------
            #  Train Generator
            # -----------------
            if i % 1 == 0:
                dataG = generator(z)
                predG = discriminator(dataG)
                lossG = -torch.mean(predG)
                lossG.backward()
                optimizer_G.step()
                if inspectionInterval > 0 and batches_done % inspectionInterval == 0:
                    dataG = dataG.detach().cpu().numpy()
                    for k in range(5):
                        fileName = '{}_{}.png'.format(batches_done // 10, k)
                        Wave.multiSensor(dataG[k, :, :], inspectionPath, fileName)
                batches_done += 1

            if i == 0 and epoch % 5 == 0:
                print(
                    "[Epoch %d/%d] [D loss: %.3f+%.3f] [G loss: %.3f]"
                    % (epoch, epochs, lossDW.item(), lossGP.item() * lambda_gp, lossG.item())
                )

        if modelInterval > 0 and epoch % modelInterval == 0:
            if not os.path.isdir(modelPath):
                os.makedirs(modelPath)
            fileNameG = 'gen_' + str(epoch) + '.pkl'
            fileNameD = 'dis_' + str(epoch) + '.pkl'
            fullnameG = os.path.join(modelPath, fileNameG)
            fullnameD = os.path.join(modelPath, fileNameD)
            torch.save(generator.state_dict(), fullnameG)
            torch.save(discriminator.state_dict(), fullnameD)


def sample(localModel: str, batch: int, epoch: int, outputPath: str):
    if not os.path.isdir(outputPath):
        os.makedirs(outputPath)
    fullPath = os.path.join(outputPath, 'samples.npy')
    generator = Generator2()
    generator.load_state_dict(torch.load(localModel))
    generator.eval()
    outputs = []
    for e in range(epoch):
        z = torch.autograd.Variable(torch.FloatTensor(numpy.random.normal(0, 1, (batch, 100))))
        outputs.append(generator(z).detach().cpu().numpy())
    outputs = numpy.concatenate(outputs, axis=0)
    numpy.save(fullPath, outputs)


if __name__ == '__main__':
    trainData, evalData, testData = GenDataset.genWR2023DatasetRand()
    for singleFaultData in trainData:
        faultType = singleFaultData.label
        if faultType == 0:
            continue
        dataset = Dataset1D.SDHandler([singleFaultData])
        train(dataset, epochs=10000, inspectionPath='./result/wgangp/inspection/' + str(faultType),
              inspectionInterval=5000, modelPath='./result/wgangp/model/' + str(faultType), modelInterval=5000)
        sample(localModel='./result/wgangp/model/' + str(faultType) + '/gen_10000.pkl', batch=50, epoch=10,
               outputPath='./result/wgangp/sample/' + str(faultType))
