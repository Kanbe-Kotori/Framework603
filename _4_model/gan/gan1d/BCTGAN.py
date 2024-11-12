import os

import numpy
import torch
import torch.nn as nn

from _3_processing.dataset import Dataset1D
from _4_model.diffusion import GenDataset
from _7_visualization import WaveformVisualization as Wave


class ConvTransformerBlock(nn.Module):
    def __init__(self, inChannel, outChannel, seqLen, dropout=0.0):
        super(ConvTransformerBlock, self).__init__()

        self.deconv1 = nn.Sequential(
            nn.ConvTranspose1d(inChannel, outChannel, kernel_size=4, stride=2, padding=1),
            nn.ReLU()
        )

        self.deconv2 = nn.Sequential(
            nn.ConvTranspose1d(outChannel, outChannel, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm1d(outChannel),
            nn.ReLU()
        )

        self.ln1 = nn.LayerNorm([seqLen*2, outChannel])
        self.mha = nn.MultiheadAttention(embed_dim=outChannel, num_heads=4, dropout=dropout)
        self.dropout1 = nn.Dropout(dropout)

        self.ln2 = nn.LayerNorm([seqLen*2, outChannel])
        self.deconv_ffn = nn.Sequential(
            nn.ConvTranspose1d(outChannel, outChannel, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm1d(outChannel),
        )
        self.dropout2 = nn.Dropout(dropout)

    def forward(self, x):
        x1 = self.deconv1(x)

        x2 = x1 + self.deconv2(x1)

        x_ln1 = self.ln1(x2.transpose(1, 2))
        attn_output, _ = self.mha(x_ln1, x_ln1, x_ln1)
        x3 = x2 + self.dropout1(attn_output.transpose(1, 2))

        x_ln2 = self.ln2(x3.transpose(1, 2))
        x4 = x3 + self.dropout2(self.deconv_ffn(x_ln2.transpose(1, 2)))

        return x4


class Generator(nn.Module):
    def __init__(self, noiseDim=128):
        super(Generator, self).__init__()

        self.fc = nn.Sequential(
            nn.Linear(noiseDim, 256 * 16),
            nn.ReLU()
        )

        self.transformer_blocks = nn.Sequential(
            ConvTransformerBlock(256, 128, 16),
            ConvTransformerBlock(128, 64, 32),
            ConvTransformerBlock(64, 32, 64)
        )

        self.output_layer = nn.Sequential(
            nn.ConvTranspose1d(32, 18, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm1d(18),
            nn.Tanh()
        )

    def forward(self, z):
        x = self.fc(z)
        x = x.view(x.size(0), -1, 16)
        x = self.transformer_blocks(x)
        x = self.output_layer(x)
        return x


class Discriminator(nn.Module):
    def __init__(self):
        super(Discriminator, self).__init__()
        self.fc = nn.Sequential(
            nn.Linear(18 * 128, 512),
            nn.LeakyReLU(0.2),
            nn.Linear(512, 256),
            nn.LeakyReLU(0.2),
            nn.Linear(256, 128),
            nn.LeakyReLU(0.2),
            nn.Linear(128, 1),
            nn.Sigmoid()
        )

    def forward(self, x):
        x = x.view(x.size(0), -1)
        x = self.fc(x)
        return x


def train(dataset: Dataset1D.Dataset1D, epochs: int = 100000, inspectionPath: str = '', inspectionInterval: int = 4000,
          modelPath: str = '', modelInterval: int = 20000):
    dataLoader = dataset.getLoader(50)

    GPU: bool = torch.cuda.is_available()
    generator = Generator()
    discriminator = Discriminator()
    bceLoss = nn.BCELoss()

    if GPU:
        generator.cuda()
        discriminator.cuda()
        bceLoss.cuda()

    optimizer_G = torch.optim.Adam(generator.parameters(), lr=0.0002, betas=(0.5, 0.999))
    optimizer_D = torch.optim.Adam(discriminator.parameters(), lr=0.0002, betas=(0.5, 0.999))

    # ----------
    #  Training
    # ----------

    batches_done = 0
    for epoch in range(1, epochs + 1):
        for i, (dataR, label) in enumerate(dataLoader):
            if GPU:
                (dataR, label) = (dataR.cuda(), label.cuda())

            valid = torch.ones((dataR.shape[0], 1), requires_grad=False).cuda()
            fake = torch.zeros((dataR.shape[0], 1), requires_grad=False).cuda()
            z = torch.randn(dataR.shape[0], 128).cuda()
            # ---------------------
            #  Train Discriminator
            # ---------------------
            if i % 2 == 0:
                discriminator.train()
                optimizer_D.zero_grad()

                dataG = generator(z).detach()

                predR = discriminator(dataR)
                predG = discriminator(dataG)
                lossDR = bceLoss(predR, valid)
                lossDG = bceLoss(predG, fake)
                lossD = lossDR + lossDG

                lossD.backward()
                optimizer_D.step()

            # -----------------
            #  Train Generator
            # -----------------
            if i % 1 == 0:
                generator.train()
                optimizer_G.zero_grad()

                dataG = generator(z)
                predG = discriminator(dataG)
                lossG = bceLoss(predG, valid)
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
                    % (epoch, epochs, lossDR.item(), lossDG.item(), lossG.item())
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
        train(dataset, epochs=epoch, inspectionPath='./result/bctgan/inspection/' + str(faultType),
              inspectionInterval=5000, modelPath='./result/bctgan/model/' + str(faultType), modelInterval=2000)

        for idx in range(1, 6):
            sample(localModel='./result/bctgan/model/{}/gen_{}.pkl'.format(faultType, idx * (epoch//5)), batch=50, epoch=10,
                   outputPath='./result/bctgan/sample_{}/{}'.format(idx, faultType))
