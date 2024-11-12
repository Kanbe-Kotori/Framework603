import os
import numpy
import torch
import torch.nn as nn
from sklearn.neighbors import NearestNeighbors

from _3_processing.dataset import Dataset1D
import _7_visualization.WaveformVisualization as Wave
from _4_model.diffusion import GenDataset


class Encoder(nn.Module):
    def __init__(self, label=8):
        super(Encoder, self).__init__()
        self.fc = nn.Sequential(
            nn.Linear(18*128, 1024),
            nn.LeakyReLU(0.2),
            nn.Linear(1024, 512),
            nn.LeakyReLU(0.2),
            nn.Linear(512, 256),
            nn.LeakyReLU(0.2),
            nn.Linear(256, 128),
        )
        self.label_embedding = nn.Embedding(label, 128)

    def forward(self, x, labels):
        x = x.view(x.size(0), -1)
        x = self.fc(x)
        label_emb = self.label_embedding(labels)
        return x + label_emb


class Generator(nn.Module):
    def __init__(self):
        super(Generator, self).__init__()
        self.model = nn.Sequential(
            nn.Linear(128, 256),
            nn.ReLU(),
            nn.Linear(256, 512),
            nn.ReLU(),
            nn.Linear(512, 1024),
            nn.ReLU(),
            nn.Linear(1024, 18 * 128),
            nn.Tanh()
        )

    def forward(self, z):
        z = self.model(z)
        z = z.view(z.size(0), 18, 128)
        return z


class Discriminator(nn.Module):
    def __init__(self, num_classes=8):
        super(Discriminator, self).__init__()
        self.fc = nn.Sequential(
            nn.Linear(18 * 128, 1024),
            nn.LeakyReLU(0.2),
            nn.Linear(1024, 512),
            nn.LeakyReLU(0.2),
            nn.Linear(512, 256),
            nn.LeakyReLU(0.2),
            nn.Linear(256, 128),
            nn.LeakyReLU(0.2)
        )
        self.fc_real_fake = nn.Linear(128, 1)
        self.fc_class = nn.Linear(128, num_classes)

    def latent(self, x):
        x = x.view(x.size(0), -1)
        x = self.fc(x)
        return x

    def forward(self, x):
        x = self.latent(x)
        real_fake = torch.sigmoid(self.fc_real_fake(x))
        class_pred = self.fc_class(x)
        return real_fake, class_pred


def train(dataset: Dataset1D.Dataset1D, P: int = 100000, inspectionPath: str = '', inspectionInterval: int = 2000,
          modelPath: str = '', modelInterval: int = 20000):
    batchSize = 32
    dataloader = dataset.getLoader(batchSize)

    MSELoss = torch.nn.MSELoss()
    XELoss = torch.nn.CrossEntropyLoss()

    GPU: bool = torch.cuda.is_available()
    encoder = Encoder()
    generator = Generator()
    discriminator = Discriminator()

    if GPU:
        encoder.cuda()
        generator.cuda()
        discriminator.cuda()
        MSELoss.cuda()
        XELoss.cuda()

    optimizerE = torch.optim.Adam(encoder.parameters(), lr=0.0002, betas=(0.5, 0.999))
    optimizerG = torch.optim.Adam(generator.parameters(), lr=0.0002, betas=(0.5, 0.999))
    optimizerD = torch.optim.Adam(discriminator.parameters(), lr=0.0002, betas=(0.5, 0.999))

    # ----------
    #  Training
    # ----------

    for p in range(1, P + 1):
        # ---------------------
        #  Train Discriminator
        # ---------------------
        for _ in range(5):
            discriminator.train()
            optimizerD.zero_grad()

            dataRaw, realLabels = next(iter(dataloader))
            if GPU:
                (dataRaw, realLabels) = (dataRaw.cuda(), realLabels.cuda())

            latent = encoder(dataRaw, realLabels)
            dataG = generator(latent)
            predR, clsR = discriminator(dataRaw)
            predF, clsF = discriminator(dataG.detach())

            lossDP = (torch.mean(predF) - torch.mean(predR)) / 2
            lossDC = (XELoss(clsR, realLabels) + XELoss(clsF, realLabels)) / 2 * 10
            lossD = lossDP + lossDC

            pred = numpy.concatenate([clsR.data.cpu().numpy(), clsF.data.cpu().numpy()], axis=0)
            gt = numpy.concatenate([realLabels.data.cpu().numpy(), realLabels.data.cpu().numpy()], axis=0)
            clsAcc = numpy.mean(numpy.argmax(pred, axis=1) == gt)

            lossD.backward()
            optimizerD.step()

            for param in discriminator.parameters():
                param.data.clamp_(-0.01, 0.01)

        # -----------------
        #  Train Generator
        # -----------------
        encoder.train()
        generator.train()
        optimizerE.zero_grad()
        optimizerG.zero_grad()

        dataRaw, realLabels = next(iter(dataloader))
        if GPU:
            (dataRaw, realLabels) = (dataRaw.cuda(), realLabels.cuda())

        latent = encoder(dataRaw, realLabels)
        dataG = generator(latent)
        predF, clsF = discriminator(dataG.detach())

        lossGP = -torch.mean(predF)
        lossGC = XELoss(clsF, realLabels) * 10
        lossGR = MSELoss(dataG, dataRaw) * 10
        lossGF = MSELoss(latent, discriminator.latent(dataRaw))

        lossG = lossGP+lossGC+lossGR+lossGF
        lossG.backward()
        optimizerE.step()
        optimizerG.step()

        if p % 100 == 0:
            print(
                "[iterator %d/%d] [D loss: %.3f+%.3f, acc: %d%%] [G loss: %.3f+%.3f+%.3f+%.3f]"
                % (p, P, lossDP.item(), lossDC.item(), 100 * clsAcc, lossGP.item(), lossGC.item(), lossGR.item(), lossGF.item())
            )

        if p % inspectionInterval == 0:
            if not os.path.isdir(inspectionPath):
                os.makedirs(inspectionPath)
            for j in range(5):
                Wave.multiSensor(dataG[j].detach().cpu().numpy(), inspectionPath, '{}_{}.png'.format(p, j))

        if p % modelInterval == 0:
            if not os.path.isdir(modelPath):
                os.makedirs(modelPath)
            fileNameE = 'enc_' + str(p) + '.pkl'
            fileNameG = 'gen_' + str(p) + '.pkl'
            fileNameD = 'dis_' + str(p) + '.pkl'
            fullnameE = os.path.join(modelPath, fileNameE)
            fullnameG = os.path.join(modelPath, fileNameG)
            fullnameD = os.path.join(modelPath, fileNameD)
            torch.save(encoder.state_dict(), fullnameE)
            torch.save(generator.state_dict(), fullnameG)
            torch.save(discriminator.state_dict(), fullnameD)


def sample(trainDataset: Dataset1D.Dataset1D, encoderPath: str, generatorPath: str, num: int, outputPath: str):
    GPU: bool = torch.cuda.is_available()
    encoder = Encoder()
    encoder.load_state_dict(torch.load(encoderPath))
    encoder.eval()
    generator = Generator()
    generator.load_state_dict(torch.load(generatorPath))
    generator.eval()

    if GPU:
        encoder.cuda()
        generator.cuda()

    latent_vectors = []
    labels = []

    for data, label in trainDataset.getLoader(50):
        if GPU:
            data = data.cuda()
            label = label.cuda()
        latent = encoder(data, label)
        latent_vectors.append(latent.detach().cpu().numpy())
        labels.append(label.cpu().numpy())

    latent_vectors = numpy.concatenate(latent_vectors, axis=0)
    labels = numpy.concatenate(labels, axis=0)
    latent_by_label = {}
    for latent, label in zip(latent_vectors, labels):
        if label not in latent_by_label:
            latent_by_label[label] = []
        latent_by_label[label].append(latent)

    for label, latents in latent_by_label.items():
        latents = numpy.array(latents)
        nbrs = NearestNeighbors(n_neighbors=5, algorithm='ball_tree').fit(latents)

        for _ in range(num):
            idx = numpy.random.randint(0, len(latents))
            latent_n = latents[idx]

            _, indices = nbrs.kneighbors([latent_n])

            indices = indices[0][1:]
            random_idx = numpy.random.choice(indices)
            latent_m = latents[random_idx]

            epsilon = numpy.random.randn(*latent_n.shape)
            rand_factor = numpy.random.rand()
            new_latent = latent_n + rand_factor * (latent_n - latent_m) + 0. * epsilon
            new_latent_tensor = torch.tensor(new_latent, dtype=torch.float32).unsqueeze(0)
            if GPU:
                new_latent_tensor = new_latent_tensor.cuda()

            generated_sample = generator(new_latent_tensor)
            generated_sample = generated_sample.detach().cpu().numpy()
            path = os.path.join(outputPath, str(label))
            if not os.path.isdir(path):
                os.makedirs(path)
            fullPath = os.path.join(path, 'samples.npy')
            numpy.save(fullPath, generated_sample)


if __name__ == '__main__':
    trainData, evalData, testData = GenDataset.genWR2023DatasetRand()
    dataset = Dataset1D.SDHandler([d for d in trainData if d.label != 0])

    p = 100000
    m = 20000
    train(dataset, inspectionPath='./result/CFGAN/inspection', modelPath='./result/CFGAN/model', P=p, modelInterval=m)
    sample(dataset, './result/CFGAN/model/enc_{}.pkl'.format(p), './result/CFGAN/model/gen_{}.pkl'.format(p), 500,
           './result/CFGAN/sample')
    # for epoch in range(1, 6):
    #     sample(
    #         dataset,
    #         './result/CFGAN/model/enc_{}.pkl'.format(m * epoch),
    #         './result/CFGAN/model/gen_{}.pkl'.format(m * epoch),
    #         500,
    #         './result/CFGAN/sample_{}'.format(epoch)
    #     )
