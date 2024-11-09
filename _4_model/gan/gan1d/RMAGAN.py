import os

import numpy
import torch
import torch.nn as nn
import torch.nn.functional as F

from _3_processing.dataset import Dataset1D
from _4_model.diffusion import GenDataset
from _7_visualization import WaveformVisualization as Wave


class ASA(nn.Module):
    def __init__(self, numChannel):
        super(ASA, self).__init__()
        self.channels = numChannel
        self.queryConv = nn.Conv1d(numChannel, numChannel, 1)
        self.keyConv = nn.Conv1d(numChannel, numChannel, 1)
        self.valueConv = nn.Conv1d(numChannel, numChannel, 1)
        self.linear = nn.Linear(numChannel, numChannel)

    def forward(self, x):
        QSA = self.queryConv(x)
        KSA = self.keyConv(x)
        VSA = self.valueConv(x)

        ASA = F.adaptive_avg_pool1d(QSA, QSA.size(-1))
        MSA = F.adaptive_max_pool1d(KSA, KSA.size(-1))
        ScoreSA = F.softmax(torch.exp(ASA * MSA), dim=-1)

        attention_map = ScoreSA * VSA
        attention_map = attention_map.permute(0, 2, 1)
        OSA = self.linear(attention_map)

        return OSA.permute(0, 2, 1)


class MHSA(nn.Module):
    def __init__(self, channels, num_heads=8):
        super(MHSA, self).__init__()
        self.mha = nn.MultiheadAttention(embed_dim=channels, num_heads=num_heads, batch_first=True)

    def forward(self, x):
        x = x.permute(0, 2, 1)
        OMA, _ = self.mha(x, x, x)
        return OMA.permute(0, 2, 1)


class RMAModule(nn.Module):
    def __init__(self, channels, num_heads=8):
        super(RMAModule, self).__init__()
        self.msa = MHSA(channels, num_heads)
        self.asa = ASA(channels)
        self.dropout = nn.Dropout(0.5)

        self.lambda1 = nn.Parameter(torch.zeros(1))
        self.lambda2 = nn.Parameter(torch.zeros(1))

    def forward(self, x):
        OMA = self.lambda1 * self.dropout(self.msa(x))
        OSA = self.lambda2 * self.dropout(self.asa(x))
        return OMA + OSA + x


class Generator(nn.Module):
    def __init__(self, noiseDim=128, labelDim=8, outChannel=18, length=128):
        super(Generator, self).__init__()

        self.labelFC = nn.Sequential(
            nn.Embedding(labelDim, noiseDim),
            nn.Linear(noiseDim, 128 * (length // 16))
        )

        self.noiseFC = nn.Linear(noiseDim, 128 * (length // 16))

        self.gen = nn.Sequential(
            nn.Upsample(scale_factor=2),
            nn.Conv1d(256, 128, kernel_size=3, stride=1, padding=1),
            nn.LeakyReLU(0.2),
            nn.LayerNorm([128, length // 8]),
            RMAModule(128),

            nn.Upsample(scale_factor=2),
            nn.Conv1d(128, 64, kernel_size=3, stride=1, padding=1),
            nn.LeakyReLU(0.2),
            nn.LayerNorm([64, length // 4]),
            RMAModule(64),

            nn.Upsample(scale_factor=2),
            nn.Conv1d(64, 32, kernel_size=3, stride=1, padding=1),
            nn.LeakyReLU(0.2),
            nn.LayerNorm([32, length // 2]),

            nn.Upsample(scale_factor=2),
            nn.Conv1d(32, outChannel, kernel_size=3, stride=1, padding=1),
            nn.Tanh()
        )

    def forward(self, z, labels):
        labelEmb = self.labelFC(labels)
        noiseEmb = self.noiseFC(z)

        x = torch.cat([noiseEmb, labelEmb], dim=1)
        x = x.view(x.size(0), 256, -1)

        return self.gen(x)


class Discriminator(nn.Module):
    def __init__(self, labelDim=8, inChannel=18, length=128):
        super(Discriminator, self).__init__()

        self.labelFC = nn.Sequential(
            nn.Embedding(labelDim, length),
            nn.Linear(length, inChannel * length)
        )

        self.disc = nn.Sequential(
            nn.Conv1d(inChannel * 2, 64, kernel_size=3, stride=1, padding=1),
            nn.LeakyReLU(0.2),
            nn.LayerNorm([64, length]),
            nn.MaxPool1d(kernel_size=2, stride=2),

            nn.Conv1d(64, 128, kernel_size=3, stride=1, padding=1),
            nn.LeakyReLU(0.2),
            nn.LayerNorm([128, length // 2]),
            nn.MaxPool1d(kernel_size=2, stride=2),
            RMAModule(128),

            nn.Conv1d(128, 256, kernel_size=3, stride=1, padding=1),
            nn.LeakyReLU(0.2),
            nn.LayerNorm([256, length // 4]),
            nn.MaxPool1d(kernel_size=2, stride=2),

            nn.Flatten(),
            nn.Linear(256 * (length // 8), 1)
        )

    def forward(self, x, labels):
        labelEmb = self.labelFC(labels).view(x.size(0), -1, x.size(-1))
        x = torch.cat([x, labelEmb], dim=1)
        return self.disc(x)


def train(dataset: Dataset1D.Dataset1D, epochs: int = 100000, inspectionPath: str = '', inspectionInterval: int = 4000,
          modelPath: str = '', modelInterval: int = 20000):
    dataLoader = dataset.getLoader(50)
    lambda_gp = 5

    GPU: bool = torch.cuda.is_available()
    generator = Generator()
    discriminator = Discriminator()

    if GPU:
        generator.cuda()
        discriminator.cuda()

    optimizer_G = torch.optim.Adam(generator.parameters(), lr=0.0002, betas=(0.5, 0.999))
    optimizer_D = torch.optim.Adam(discriminator.parameters(), lr=0.0002, betas=(0.5, 0.999))

    def computeGP(D, real_samples, fake_samples, labels):
        alpha = torch.rand(real_samples.size(0), 1, 1).cuda()
        interpolates = (alpha * real_samples + ((1 - alpha) * fake_samples)).requires_grad_(True)
        d_interpolates = D(interpolates, labels)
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
            if i % 1 == 0:
                discriminator.train()
                optimizer_D.zero_grad()

                dataG = generator(z, label)

                predR = discriminator(dataR, label)
                predG = discriminator(dataG, label)
                lossDW = -torch.mean(predR) + torch.mean(predG)
                lossGP = lambda_gp * computeGP(discriminator, dataR.data, dataG.data, label)
                lossD = lossDW + lossGP

                lossD.backward()
                optimizer_D.step()

            # -----------------
            #  Train Generator
            # -----------------
            if i % 1 == 0:
                generator.train()
                optimizer_G.zero_grad()

                dataG = generator(z, label)
                predG = discriminator(dataG, label)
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
    generator = Generator()
    generator.load_state_dict(torch.load(localModel))
    generator.eval()

    for fault in range(1, 8):
        faultPath = os.path.join(outputPath, str(fault))
        if not os.path.isdir(faultPath):
            os.makedirs(faultPath)
        fullPath = os.path.join(faultPath, 'samples.npy')

        outputs = []
        for e in range(epoch):
            z = torch.randn(batch, 128)
            label = torch.full((batch,), fault, dtype=torch.long)
            outputs.append(generator(z, label).detach().numpy())
        outputs = numpy.concatenate(outputs, axis=0)
        numpy.save(fullPath, outputs)


if __name__ == '__main__':
    trainData, evalData, testData = GenDataset.genWR2023DatasetRand()

    trainData = [d for d in trainData if d.label != 0]
    dataset = Dataset1D.SDHandler(trainData)

    epoch = 10000
    train(dataset, epochs=epoch, inspectionPath='./result/rmagan/inspection/',
          inspectionInterval=5000, modelPath='./result/rmagan/model/', modelInterval=2000)
    sample(localModel='./result/rmagan/model/gen_{}.pkl'.format(epoch), batch=50, epoch=10,
           outputPath='./result/rmagan/sample')
