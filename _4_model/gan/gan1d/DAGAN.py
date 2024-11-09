import os

import numpy
import torch
import torch.nn as nn
import torch.nn.functional as F

from _3_processing.dataset import Dataset1D
from _4_model.diffusion import GenDataset
from _7_visualization import WaveformVisualization as Wave


class TAM(torch.nn.Module):
    def __init__(self, in_dim):
        super(TAM, self).__init__()
        self.chanel_in = in_dim

        self.query_conv = nn.Conv1d(in_channels=in_dim, out_channels=in_dim, kernel_size=1)
        self.key_conv = nn.Conv1d(in_channels=in_dim, out_channels=in_dim, kernel_size=1)
        self.value_conv = nn.Conv1d(in_channels=in_dim, out_channels=in_dim, kernel_size=1)
        self.gamma = nn.Parameter(torch.zeros(1))

        self.softmax = nn.Softmax(dim=-1)

    def forward(self, x):
        m_batchsize, C, length = x.size()
        proj_query = self.query_conv(x).view(m_batchsize, -1, length).permute(0, 2, 1)
        proj_key = self.key_conv(x).view(m_batchsize, -1, length)
        energy = torch.bmm(proj_query, proj_key)
        attention = self.softmax(energy)
        proj_value = self.value_conv(x).view(m_batchsize, -1, length)

        out = torch.bmm(proj_value, attention.permute(0, 2, 1))
        out = out.view(m_batchsize, C, length)

        out = self.gamma * out + x
        return out


class CAM(torch.nn.Module):
    def __init__(self, in_dim):
        super(CAM, self).__init__()
        self.chanel_in = in_dim

        self.gamma = nn.Parameter(torch.zeros(1))
        self.softmax = nn.Softmax(dim=-1)

    def forward(self, x):
        m_batchsize, C, length = x.size()
        proj_query = x.view(m_batchsize, C, -1)
        proj_key = x.view(m_batchsize, C, -1).permute(0, 2, 1)
        energy = torch.bmm(proj_query, proj_key)
        energy_new = torch.max(energy, -1, keepdim=True)[0].expand_as(energy) - energy
        attention = self.softmax(energy_new)
        proj_value = x.view(m_batchsize, C, -1)

        out = torch.bmm(attention, proj_value)
        out = out.view(m_batchsize, C, length)

        out = self.gamma*out + x
        return out


class Generator(nn.Module):
    def __init__(self, outChannel=18):
        super(Generator, self).__init__()
        self.conv = nn.Sequential(
            nn.ConvTranspose1d(256, 128, kernel_size=4, stride=2, padding=1),
            nn.ReLU(),
            TAM(128),
            CAM(128),
            nn.ConvTranspose1d(128, 64, kernel_size=4, stride=2, padding=1),
            nn.ReLU(),
            TAM(64),
            CAM(64),
            nn.ConvTranspose1d(64, 32, kernel_size=4, stride=2, padding=1),
            nn.ReLU(),
            TAM(32),
            CAM(32),
            nn.ConvTranspose1d(32, outChannel, kernel_size=4, stride=2, padding=1),
            nn.ReLU(),
            TAM(outChannel),
            CAM(outChannel),
            nn.Tanh()
        )

    def forward(self, x):
        x = x.view(x.size(0), 256, 8)
        x = self.conv(x)
        # x = torch.clamp(x, -1, 1)
        return x


class Discriminator(nn.Module):
    def __init__(self):
        super(Discriminator, self).__init__()
        self.conv = nn.Sequential(
            TAM(18),
            CAM(18),
            nn.Conv1d(18, 32, kernel_size=4, stride=2, padding=1),
            nn.ReLU(),
            TAM(32),
            CAM(32),
            nn.Conv1d(32, 64, kernel_size=4, stride=2, padding=1),
            nn.ReLU(),
            TAM(64),
            CAM(64),
            nn.Conv1d(64, 128, kernel_size=4, stride=2, padding=1),
            nn.ReLU(),
            TAM(128),
            CAM(128),
            nn.Conv1d(128, 256, kernel_size=4, stride=2, padding=1),
            nn.ReLU(),
            nn.Flatten()
        )
        self.out = nn.Linear(2048, 1)

    def forward(self, x):
        x = self.conv(x)
        x = self.out(x)
        return x


# class Discriminator(nn.Module):
#     def __init__(self):
#         super(Discriminator, self).__init__()
#         self.fc = nn.Sequential(
#             nn.Linear(18 * 128, 512),
#             nn.LeakyReLU(0.2),
#             nn.Linear(512, 256),
#             nn.LeakyReLU(0.2),
#             nn.Linear(256, 128),
#             nn.LeakyReLU(0.2),
#             nn.Linear(128, 1),
#         )
#
#     def forward(self, x):
#         x = x.view(x.size(0), -1)
#         x = self.fc(x)
#         return x


def train(dataset: Dataset1D.Dataset1D, epochs: int = 10000, inspectionPath: str = '', inspectionInterval: int = 5000,
          modelPath: str = '', modelInterval: int = 2000):
    dataLoader = dataset.getLoader(50)
    lambda_gp = 10

    GPU: bool = torch.cuda.is_available()
    generator = Generator()
    discriminator = Discriminator()

    if GPU:
        generator.cuda()
        discriminator.cuda()

    optimizer_G = torch.optim.Adam(generator.parameters(), lr=0.0002, betas=(0.5, 0.999))
    optimizer_D = torch.optim.Adam(discriminator.parameters(), lr=0.0002, betas=(0.5, 0.999))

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

            z = torch.randn(dataR.shape[0], 2048).cuda()
            # ---------------------
            #  Train Discriminator
            # ---------------------
            if i % 2 == 0:
                optimizer_D.zero_grad()

                dataG = generator(z)

                predR = F.softplus(1-discriminator(dataR))
                predG = F.softplus(1+discriminator(dataG))
                lossDW = torch.mean(predR) + torch.mean(predG)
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
                predG = F.softplus(1+discriminator(dataG))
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
    generator = Generator()
    generator.load_state_dict(torch.load(localModel))
    generator.eval()
    outputs = []
    for e in range(epoch):
        z = torch.randn(batch, 2048)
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
        train(dataset, epochs=epoch, inspectionPath='./result/dagan/inspection/' + str(faultType),
              inspectionInterval=5000, modelPath='./result/dagan/model/' + str(faultType), modelInterval=2000)

        sample(localModel='./result/dagan/model/{}/gen_{}.pkl'.format(faultType, epoch), batch=50, epoch=10,
               outputPath='./result/dagan/sample/{}'.format(faultType))

