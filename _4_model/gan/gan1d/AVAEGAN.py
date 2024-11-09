import os

import numpy
import torch
import torch.nn as nn

from _3_processing.dataset import Dataset1D
from _4_model.diffusion import GenDataset
from _7_visualization import WaveformVisualization as Wave


class SelfAttention1D(nn.Module):
    def __init__(self, in_dim):
        super(SelfAttention1D, self).__init__()
        self.attention = nn.MultiheadAttention(embed_dim=in_dim, num_heads=1)

    def forward(self, x):
        x = x.permute(2, 0, 1)
        attn_output, _ = self.attention(x, x, x)
        return attn_output.permute(1, 2, 0)


class Encoder(nn.Module):
    def __init__(self, in_channels=18, latent_dim=128):
        super(Encoder, self).__init__()
        self.encoder = nn.Sequential(
            nn.Conv1d(in_channels, 32, kernel_size=4, stride=2, padding=1),
            nn.LeakyReLU(0.2),
            nn.Conv1d(32, 64, kernel_size=4, stride=2, padding=1),
            nn.LeakyReLU(0.2),
            nn.Conv1d(64, 128, kernel_size=4, stride=2, padding=1),
            nn.LeakyReLU(0.2),
            nn.Flatten()
        )
        self.fc_mu = nn.Linear(128 * 16, latent_dim)
        self.fc_logvar = nn.Linear(128 * 16, latent_dim)

    def forward(self, x):
        x = self.encoder(x)
        mu = self.fc_mu(x)
        logvar = self.fc_logvar(x)
        return mu, logvar


class Generator(nn.Module):
    def __init__(self, latent_dim=128, out_channels=18):
        super(Generator, self).__init__()
        self.fc = nn.Linear(latent_dim, 128 * 16)
        self.generator = nn.Sequential(
            nn.ConvTranspose1d(128, 64, kernel_size=4, stride=2, padding=1),
            nn.ReLU(),
            SelfAttention1D(64),
            nn.ConvTranspose1d(64, 32, kernel_size=4, stride=2, padding=1),
            nn.ReLU(),
            nn.ConvTranspose1d(32, out_channels, kernel_size=4, stride=2, padding=1),
            nn.Tanh()
        )

    def reparameterize(self, mu, logvar):
        std = torch.exp(0.5 * logvar)
        eps = torch.randn_like(std)
        return mu + std * eps

    def forward(self, z):
        x = self.fc(z)
        x = x.view(x.size(0), 128, 16)
        x = self.generator(x)
        return x


# class Discriminator(nn.Module):
#     def __init__(self, in_channels=18):
#         super(Discriminator, self).__init__()
#         self.discriminator = nn.Sequential(
#             nn.Conv1d(in_channels, 32, kernel_size=4, stride=2, padding=1),
#             nn.LeakyReLU(0.2),
#             nn.Conv1d(32, 64, kernel_size=4, stride=2, padding=1),
#             nn.LeakyReLU(0.2),
#             SelfAttention1D(64),
#             nn.Conv1d(64, 128, kernel_size=4, stride=2, padding=1),
#             nn.LeakyReLU(0.2),
#             nn.Flatten(),
#             nn.Linear(128 * 16, 256),
#             nn.Linear(256, 1),
#         )
#
#     def forward(self, x):
#         return self.discriminator(x)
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
        )

    def forward(self, x):
        x = x.view(x.size(0), -1)
        x = self.fc(x)
        return x


def train(dataset: Dataset1D.Dataset1D, epochs: int = 100000, inspectionPath: str = '', inspectionInterval: int = 4000,
          modelPath: str = '', modelInterval: int = 20000):
    lambda_gp = 5
    dataLoader = dataset.getLoader(50)

    GPU: bool = torch.cuda.is_available()
    encoder = Encoder()
    generator = Generator()
    discriminator = Discriminator()
    mseLoss = torch.nn.MSELoss()

    if GPU:
        generator.cuda()
        discriminator.cuda()
        encoder.cuda()
        mseLoss.cuda()

    # Optimizers
    optimizerE = torch.optim.Adam(encoder.parameters(), lr=0.0002, betas=(0.5, 0.999))
    optimizerG = torch.optim.Adam(generator.parameters(), lr=0.0002, betas=(0.5, 0.999))
    optimizerD = torch.optim.Adam(discriminator.parameters(), lr=0.0002, betas=(0.5, 0.999))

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

            mu, logvar = encoder(dataR)
            z = generator.reparameterize(mu, logvar)
            dataG = generator(z)

            # ---------------------
            #  Train Discriminator
            # ---------------------
            if i % 2 == 0:
                discriminator.train()
                optimizerD.zero_grad()

                predR = discriminator(dataR)
                predG = discriminator(dataG.detach())
                lossDW = -torch.mean(predR) + torch.mean(predG)
                lossGP = lambda_gp * computeGP(discriminator, dataR.data, dataG.data)
                lossD = lossDW + lossGP

                lossD.backward()
                optimizerD.step()

            # -----------------
            #  Train Generator
            # -----------------
            if i % 1 == 0:
                encoder.train()
                generator.train()
                optimizerE.zero_grad()
                optimizerG.zero_grad()

                predG = discriminator(dataG)
                lossGD = -torch.mean(predG)

                lossRecon = mseLoss(dataG, dataR)
                lossKL = -0.5 * torch.sum(1 + logvar - mu.pow(2) - logvar.exp())

                lossG = lossGD + lossRecon + lossKL
                lossG.backward()

                optimizerG.step()
                optimizerE.step()

                if inspectionInterval > 0 and batches_done % inspectionInterval == 0:
                    dataG = dataG.detach().cpu().numpy()
                    for k in range(5):
                        fileName = '{}_{}.png'.format(batches_done // 10, k)
                        Wave.multiSensor(dataG[k, :, :], inspectionPath, fileName)
                batches_done += 1

            if i == 0 and epoch % 5 == 0:
                print(
                    "[Epoch %d/%d] [D loss: %.3f+%.3f] [G loss: %.3f+%.3f+%.3f]"
                    % (epoch, epochs, lossDW.item(), lossGP.item() * lambda_gp, lossGD.item(), lossRecon.item(), lossKL.item())
                )

        if modelInterval > 0 and epoch % modelInterval == 0:
            if not os.path.isdir(modelPath):
                os.makedirs(modelPath)
            fileNameG = 'gen_' + str(epoch) + '.pkl'
            fileNameD = 'dis_' + str(epoch) + '.pkl'
            fileNameE = 'enc_' + str(epoch) + '.pkl'
            fullnameG = os.path.join(modelPath, fileNameG)
            fullnameD = os.path.join(modelPath, fileNameD)
            fullnameE = os.path.join(modelPath, fileNameE)
            torch.save(generator.state_dict(), fullnameG)
            torch.save(discriminator.state_dict(), fullnameD)
            torch.save(encoder.state_dict(), fullnameE)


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
        train(dataset, epochs=epoch, inspectionPath='./result/avaegan/inspection/' + str(faultType),
              inspectionInterval=5000, modelPath='./result/avaegan/model/' + str(faultType), modelInterval=2000)

        for idx in range(1, 6):
            sample(localModel='./result/avaegan/model/{}/gen_{}.pkl'.format(faultType, 2000 * (epoch//5)), batch=50, epoch=10,
                   outputPath='./result/avaegan/sample_{}/{}'.format(idx, faultType))
