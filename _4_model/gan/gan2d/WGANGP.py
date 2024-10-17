import os
import numpy
import torch
import torch.nn as nn
import torchvision

from _3_processing.dataset.DatasetWT import DatasetWTBase, DatasetWTLabeled


class Generator(nn.Module):
    """
    Copied from https://github.com/eriklindernoren/PyTorch-GAN,
    then deleted most of the arguments that don't actually need to be manually set every time.
    Since the original code used the MNIST dataset, which has a different image size with images in this framework,
    the number of nodes in certain layers has been adjusted.
    Just use it!
    """
    def __init__(self):
        super(Generator, self).__init__()

        def block(in_feat, out_feat, normalize=True):
            layers = [nn.Linear(in_feat, out_feat)]
            if normalize:
                layers.append(nn.BatchNorm1d(out_feat, 0.8))
            layers.append(nn.LeakyReLU(0.2, inplace=True))
            return layers

        self.model = nn.Sequential(
            # If the results are not satisfactory, you can adjust parameters here.
            *block(100, 128, normalize=False),
            *block(128, 256),
            *block(256, 512),
            *block(512, 1024),
            nn.Linear(1024, 64 * 64),
            nn.Tanh()
        )

    def forward(self, z):
        img = self.model(z)
        img = img.view(img.shape[0], 1, 64, 64)
        return img


class Discriminator(nn.Module):
    def __init__(self):
        super(Discriminator, self).__init__()

        self.model = nn.Sequential(
            # If the results are not satisfactory, you can adjust parameters here.
            nn.Linear(64 * 64, 1024),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Linear(1024, 256),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Linear(256, 1),
        )

    def forward(self, img):
        img_flat = img.view(img.shape[0], -1)
        validity = self.model(img_flat)
        return validity


def train(dataset: DatasetWTBase, epochs: int = 100000, inspectionPath: str = '', inspectionInterval: int = 4000,
          modelPath: str = '', modelInterval: int = 20000):
    """
    Train GAN model according to given dataset.

    :param dataset: dataset of WT images
    :param epochs: number of training epochs, default 100000
        (may take a long time, but the model may not converge if this value is too small)
    :param inspectionPath: output path of inspection images
    :param inspectionInterval: interval of output inspection image, default 4000.
        Negative value means no output.
    :param modelPath: output path of trained model
    :param modelInterval: interval of output models, default 20000. Negative value means no output.
        Each storage may take up to 300MB of disk, so it is not recommended to store too many intermediate models.
    :return: nil
    """
    dataLoader = dataset.getLoader(10)
    lambda_gp = 10

    GPU: bool = torch.cuda.is_available()
    generator = Generator()
    discriminator = Discriminator()

    if GPU:
        generator.cuda()
        discriminator.cuda()

    optimizer_G = torch.optim.Adam(generator.parameters(), lr=0.0002, betas=(0.5, 0.999))
    optimizer_D = torch.optim.Adam(discriminator.parameters(), lr=0.0002, betas=(0.5, 0.999))

    def compute_gradient_penalty(D, real_samples, fake_samples):
        """Calculates the gradient penalty loss for WGAN GP"""
        # Random weight term for interpolation between real and fake samples
        alpha = torch.cuda.FloatTensor(numpy.random.random((real_samples.size(0), 1, 1, 1)))
        # Get random interpolation between real and fake samples
        interpolates = (alpha * real_samples + ((1 - alpha) * fake_samples)).requires_grad_(True)
        d_interpolates = D(interpolates)
        fake = torch.autograd.Variable(torch.cuda.FloatTensor(real_samples.shape[0], 1).fill_(1.0), requires_grad=False)
        # Get gradient w.r.t. interpolates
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
        for i, (feature, label) in enumerate(dataLoader):
            if GPU:
                (feature, label) = (feature.cuda(), label.cuda())

            # Configure input
            real_imgs = torch.autograd.Variable(feature.type(torch.cuda.FloatTensor))

            # ---------------------
            #  Train Discriminator
            # ---------------------

            optimizer_D.zero_grad()

            # Sample noise as generator input
            z = torch.autograd.Variable(torch.cuda.FloatTensor(numpy.random.normal(0, 1, (feature.shape[0], 100))))

            # Generate a batch of images
            fake_imgs = generator(z)

            # Real images
            real_validity = discriminator(real_imgs)
            # Fake images
            fake_validity = discriminator(fake_imgs)
            # Gradient penalty
            gradient_penalty = compute_gradient_penalty(discriminator, real_imgs.data, fake_imgs.data)
            # Adversarial loss
            d_loss = -torch.mean(real_validity) + torch.mean(fake_validity) + lambda_gp * gradient_penalty

            d_loss.backward()
            optimizer_D.step()

            optimizer_G.zero_grad()

            # Train the generator every n_critic steps
            if i % 5 == 0:

                # -----------------
                #  Train Generator
                # -----------------

                # Generate a batch of images
                fake_imgs = generator(z)
                # Loss measures generator's ability to fool the discriminator
                # Train on fake images
                fake_validity = discriminator(fake_imgs)
                g_loss = -torch.mean(fake_validity)

                g_loss.backward()
                optimizer_G.step()

                print(
                    "[Epoch %d/%d] [Batch %d/%d] [D loss: %f] [G loss: %f]"
                    % (epoch, epochs, i, len(dataLoader), d_loss.item(), g_loss.item())
                )

                if inspectionInterval > 0 and batches_done % inspectionInterval == 0:
                    if not os.path.isdir(inspectionPath):
                        os.makedirs(inspectionPath)
                    fileName = str(batches_done) + '.png'
                    fullName = os.path.join(inspectionPath, fileName)
                    torchvision.utils.save_image(fake_imgs.data, fullName, normalize=True)

                batches_done += 5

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
    """
    Generate new samples from a locally saved trained generator model.

    :param localModel: complete filename of the model, INCLUDING the path.
    :param batch: number of new samples generated each run.
    :param epoch: total number of runs, total samples = batch * epoch.
    :param outputPath: output path for new samples.
    :return: nil
    """
    generator = Generator()
    generator.load_state_dict(torch.load(localModel))
    generator.eval()
    for e in range(epoch):
        z = torch.autograd.Variable(torch.FloatTensor(numpy.random.normal(0, 1, (batch, 100))))
        outputs = generator(z)
        for i, output in enumerate(outputs.split(1, 0)):
            output = output.resize(1, 64, 64)
            output = output * 0.5 + 0.5
            count = e * batch + i
            if not os.path.isdir(outputPath):
                os.makedirs(outputPath)
            fileName = str(count) + '.png'
            fullName = os.path.join(outputPath, fileName)
            torchvision.utils.save_image(output, fullName)


if __name__ == '__main__':
    """
    Some sample code.
    """
    for fault in range(1, 10):
        trainDataset = DatasetWTLabeled(rootPath='../../_3_processing/result/dataTrain', labelType=fault,
                                        fileList=list(range(40)))
        train(trainDataset, epochs=100000, inspectionPath='./result/wgangp/inspection/' + str(fault),
              inspectionInterval=4000, modelPath='./result/wgangp/model/' + str(fault), modelInterval=20000)

        localPath = os.path.join('./result/wgangp/model/' + str(fault), 'gen_100000.pkl')
        sample(localPath, 10, 36, './result/wgangp/sample/' + str(fault))
