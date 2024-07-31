import os
import datetime
import torch
import torch.optim as optim
import torchvision
from tqdm import tqdm

from _3_processing.dataset import DatasetWT
from _4_model.diffusion import Unet2D, Utils

GPU: bool = torch.cuda.is_available()
device = torch.device("cuda:0") if GPU else torch.device("cpu")

diffusionSteps = 1000
diffusionBeta1, diffusionBetaT = 1e-4, 0.02
epochs = 4000


def train(_dataloader, _modelDir, startFromMid=None):
    startTime = datetime.datetime.now()
    logFile = open('./logs/{}.txt'.format(startTime.strftime('%Y-%m-%d_%H-%M-%S.%f')), mode='a+')
    logFile.write(str(startTime) + '\n')

    unetModel = Unet2D.UNet(diffusionSteps, 128, [1, 2, 3, 4], [2], 2, 0.15).to(device)
    if startFromMid is not None:
        _modelPath = os.path.join(_modelDir, startFromMid)
        unetModel.load_state_dict(torch.load(_modelPath, map_location=device))

    optimizer = torch.optim.AdamW(unetModel.parameters(), lr=1e-4, weight_decay=1e-4)
    cosineScheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, epochs, 0, -1)
    warmUpScheduler = Utils.GradualWarmupScheduler(optimizer, 2., epochs // 10, cosineScheduler)
    trainer = Utils.GaussianDiffusionTrainer(
        unetModel, diffusionBeta1, diffusionBetaT, diffusionSteps).to(device)

    for epoch in range(1, epochs + 1):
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
        warmUpScheduler.step()
        if epoch % 1000 == 0:
            savePath = os.path.join(_modelDir, str(faultType), 'ckpt_{}_.pt'.format(epoch))
            torch.save(unetModel.state_dict(), savePath)

    endTime = datetime.datetime.now()
    logFile.write(str(endTime) + '\n')
    logFile.write(str(endTime - startTime) + '\n')


def sample(_modelPath, _sampleDir, sampleStartIndex=0):
    with torch.no_grad():
        model = Unet2D.UNet(diffusionSteps, 128, [1, 2, 3, 4], [2], 2, 0.).to(device)
        ckpt = torch.load(_modelPath, map_location=device)
        model.load_state_dict(ckpt)
        print("model load weight done.")
        model.eval()

        sampler = Utils.GaussianDiffusionSampler(
            model, diffusionBeta1, diffusionBetaT, diffusionSteps).to(device)
        noisyImage = torch.randn(
            size=[180, 1, 64, 64], device=device)
        saveNoisy = torch.clamp(noisyImage * 0.5 + 0.5, 0, 1)
        torchvision.utils.save_image(saveNoisy, os.path.join('./results/', 'noise.png'), nrow=8)
        sampledImgs = sampler(noisyImage)
        sampledImgs = sampledImgs * 0.5 + 0.5
        for i, img in enumerate(sampledImgs):
            fileName = os.path.join(_sampleDir, '{}.png'.format(i + sampleStartIndex))
            torchvision.utils.save_image(img, fileName, nrow=8)


transform = torchvision.transforms.Compose([
    torchvision.transforms.ToTensor(),
    torchvision.transforms.Normalize(mean=0.5, std=0.5)
])

if __name__ == '__main__':
    for faultType in [1, 2, 3, 4]:
        dataset = DatasetWT.DatasetWTLabeled(
            rootPath='./dataTrain', labelType=faultType,
            fileList=list(range(40)), mode='L', transform=transform
        )
        dataloader = dataset.getLoader(10)

        modelDir = "./results/model/{}".format(faultType)
        sampleDir = "./results/sample/{}".format(faultType)
        train(dataloader, modelDir)

        modelPath = os.path.join(modelDir, 'ckpt_{}_.pt'.format(epochs))
        for j in [0, 180]:
            sample(modelPath, sampleDir, j)
