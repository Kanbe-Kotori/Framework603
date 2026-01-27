import copy
import os
from typing import Optional
import torch
from torch import nn

import _1_dataloading.WR603RDataManager as WR603R
import _2_preprocessing.Normalization as N
import _2_preprocessing.MovingWindow as MW
import _2_preprocessing.Difference as D
import _3_processing.dataset.Dataset1D as Dataset
import _4_model.classifier.multichannel.STDGCN as STDGCN

GPU: bool = torch.cuda.is_available()


class CVAE(nn.Module):
    def __init__(self, numLabel: int, labelDim: int = 16, latentDim: int = 64, numChannel: int = 18, seqLen: int = 128):
        super().__init__()
        self.seqLen = seqLen
        self.latentDim = latentDim
        self.labelEmb = nn.Embedding(numLabel, labelDim)

        # -------- Encoder --------
        self.encoder = nn.Sequential(
            nn.Conv1d(numChannel, 32, kernel_size=4, stride=2, padding=1),  # [B, 32, 64]
            nn.ReLU(),
            nn.Conv1d(32, 64, kernel_size=4, stride=2, padding=1),            # [B, 64, 32]
            nn.ReLU(),
            nn.Conv1d(64, 128, kernel_size=4, stride=2, padding=1),           # [B, 128, 16]
            nn.ReLU(),
        )

        enc_out_dim = 128 * (seqLen // 8)

        self.fc_mu = nn.Linear(enc_out_dim + labelDim, latentDim)
        self.fc_logvar = nn.Linear(enc_out_dim + labelDim, latentDim)

        # -------- Decoder --------
        self.fc_dec = nn.Linear(latentDim + labelDim, enc_out_dim)

        self.decoder = nn.Sequential(
            nn.ConvTranspose1d(128, 64, kernel_size=4, stride=2, padding=1),  # [B, 64, 32]
            nn.ReLU(),
            nn.ConvTranspose1d(64, 32, kernel_size=4, stride=2, padding=1),   # [B, 32, 64]
            nn.ReLU(),
            nn.ConvTranspose1d(32, numChannel, kernel_size=4, stride=2, padding=1),  # [B, 18, 128]
            nn.Tanh()
        )

    def reparameterize(self, mu, logvar):
        std = torch.exp(0.5 * logvar)
        eps = torch.randn_like(std)
        return mu + eps * std

    def encode(self, x, labels):
        h = self.encoder(x)                       # [B, 128, 16]
        h = h.view(h.size(0), -1)                 # [B, *]

        y_emb = self.labelEmb(labels)             # [B, label_emb_dim]
        h = torch.cat([h, y_emb], dim=1)

        mu = self.fc_mu(h)
        logvar = self.fc_logvar(h)

        return mu, logvar

    def decode(self, z, labels):
        y_emb = self.labelEmb(labels)             # [B, label_emb_dim]
        z = torch.cat([z, y_emb], dim=1)

        h = self.fc_dec(z)
        h = h.view(h.size(0), 128, self.seqLen // 8)

        x_hat = self.decoder(h)
        return x_hat

    def forward(self, x, labels):
        mu, logvar = self.encode(x, labels)
        z = self.reparameterize(mu, logvar)
        x_hat = self.decode(z, labels)
        return x_hat, mu, logvar


def expandModel(oldModel, n: int, freezeOld=False):
    """
    Clone and expand oldModel
    :param oldModel: must have "output" layer (nn.Linear)
    :param n: number of new classes
    :param freezeOld: whether to freeze old class weights in output layer
    :return: newModel
    """
    newModel = copy.deepcopy(oldModel)

    numClassOld = oldModel.output.out_features
    in_features = oldModel.output.in_features

    new_output = torch.nn.Linear(in_features, numClassOld + n)

    with torch.no_grad():
        new_output.weight[:numClassOld].copy_(oldModel.output.weight)
        new_output.bias[:numClassOld].copy_(oldModel.output.bias)

    if freezeOld:
        weight_mask = torch.ones_like(new_output.weight).cuda()
        bias_mask = torch.ones_like(new_output.bias).cuda()

        weight_mask[:numClassOld] = 0.0
        bias_mask[:numClassOld] = 0.0

        new_output.weight.register_hook(lambda grad: grad * weight_mask)
        new_output.bias.register_hook(lambda grad: grad * bias_mask)

    newModel.output = new_output
    return newModel


def expandVAE(oldVAE: CVAE, n: int):
    newVAE = copy.deepcopy(oldVAE)

    prevClass = oldVAE.labelEmb.num_embeddings
    embDim = oldVAE.labelEmb.embedding_dim
    newEmbLayer = nn.Embedding(prevClass + n, embDim)

    with torch.no_grad():
        newEmbLayer.weight[:prevClass] = oldVAE.labelEmb.weight
        nn.init.normal_(newEmbLayer.weight[prevClass:], mean=0.0, std=0.02)
    newVAE.labelEmb = newEmbLayer

    return newVAE


def trainVAE(dataset: Dataset.Dataset1D, newModel: CVAE, oldModel: Optional[CVAE],
             prevClass: int = 0, newClass: int = 0, epochs: int = 200, lr: float = 0.001, ratio=0.5) -> CVAE:
    if GPU:
        newModel.cuda()

    if oldModel is not None:
        oldModel.eval()
        oldModel.cuda()
    newModel.train()

    dataloader = dataset.getLoader(64)
    optimizer = torch.optim.Adam(newModel.parameters(), lr=lr)

    for epoch in range(1, epochs+1):
        lossCount1, lossCount2 = 0, 0
        for feature, label in dataloader:
            if GPU:
                (feature, label) = (feature.cuda(), label.cuda())

            if oldModel is not None and prevClass > 0:
                numSample = int(feature.size(0) * prevClass * ratio / newClass)
                prevLabel = torch.randint(0, prevClass, [numSample])
                rand = torch.randn(numSample, newModel.latentDim)
                if GPU:
                    (prevLabel, rand) = (prevLabel.cuda(), rand.cuda())

                with torch.no_grad():
                    prevSample = oldModel.decode(rand, prevLabel).detach()

                featureAll = torch.cat([feature, prevSample], dim=0)
                labelAll = torch.cat([label, prevLabel], dim=0)
            else:
                featureAll, labelAll = feature, label

            featureRecon, mu, logVar = newModel(featureAll, labelAll)
            lossRecon = nn.functional.mse_loss(featureRecon, featureAll, reduction="mean")
            lossKL = -0.5 * torch.mean(1 + logVar - mu.pow(2) - logVar.exp())
            loss = lossRecon + lossKL
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            lossCount1 += lossRecon.item()
            lossCount2 += lossKL.item()
        if epoch % 10 == 0:
            print('vae loss: {:.3f}+{:.3f}'.format(lossCount1, lossCount2))

    return newModel


def stageTrain(dataset: Dataset.Dataset1D, vae: Optional[torch.nn.Module], newModel: torch.nn.Module,
               prevClass: int = 0, newClass: int = 0, epochs: int = 300, lr: float = 0.001):

    print(dataset.count())
    dataloader = dataset.getLoader(64)

    if vae is not None:
        vae.eval()
    newModel.train()

    ceLoss = torch.nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(newModel.parameters(), lr=lr, weight_decay=5e-4)
    scheduler = torch.optim.lr_scheduler.MultiStepLR(optimizer, [int(epochs * 0.25), int(epochs * 0.5), int(epochs * 0.75)], gamma=0.5)

    if GPU:
        if vae is not None:
            vae.cuda()
        newModel.cuda()
        ceLoss.cuda()

    for epoch in range(1, epochs + 1):
        correctCount, lossCount = 0, 0

        for (feature, label) in dataloader:
            if GPU:
                (feature, label) = (feature.cuda(), label.cuda())

            optimizer.zero_grad()

            if vae is not None and prevClass > 0:
                numSample = feature.size(0) * prevClass // newClass
                prevLabel = torch.randint(0, prevClass, [numSample])
                rand = torch.randn(numSample, vae.latentDim)
                if GPU:
                    (prevLabel, rand) = (prevLabel.cuda(), rand.cuda())

                with torch.no_grad():
                    prevSample = vae.decode(rand, prevLabel).detach()

                featureAll = torch.cat([feature, prevSample], dim=0)
                labelAll = torch.cat([label, prevLabel], dim=0)
            else:
                featureAll, labelAll = feature, label

            predict = newModel(featureAll, diffed=False)
            loss = ceLoss(predict, labelAll)

            loss.backward()
            optimizer.step()

            (_, outputType) = torch.max(predict.data, 1)
            correctCount += torch.eq(outputType[:feature.shape[0]], label).sum().item()
            lossCount += loss.item()
        if epoch % 10 == 0:
            print('epoch {} correct rate: {:.2f}%'.format(epoch, 100 * correctCount / len(dataset)))
            print('loss: {:.3f}'.format(lossCount))
        scheduler.step()

    return newModel


def stageTest(dataset: Dataset.Dataset1D, model: torch.nn.Module):
    dataloader = dataset.getLoader(64)

    model.eval()
    if GPU:
        model.cuda()

    correctCount = 0
    for (feature, label) in dataloader:
        if GPU:
            (feature, label) = (feature.cuda(), label.cuda())
        modelOutputs = model(feature, diffed=False)
        (_, outputType) = torch.max(modelOutputs, 1)
        correctCount += torch.eq(outputType, label).sum().item()
    testAcc = correctCount / len(dataset)
    # print('test correct rate: {:.2f}%'.format(100 * testAcc))
    return 100 * testAcc


if __name__ == '__main__':
    stage1Data = WR603R.labeledFault(["normal", "falan", "gunziguding", "gunzimosun", "gunziqueshi"], 0)
    stage2Data = WR603R.labeledFault(["tanhuang2", "xuangua"], 0)
    stage3Data = WR603R.labeledFault(["gunzikasi_rightback", "gunziqueshi_rightback"], 0)
    stage4Data = WR603R.labeledFault(["falan_2mm", "tanhuang"], 0)

    stage1Data = [WR603R.serialize(d) for d in stage1Data]
    stage2Data = [WR603R.serialize(d) for d in stage2Data]
    stage3Data = [WR603R.serialize(d) for d in stage3Data]
    stage4Data = [WR603R.serialize(d) for d in stage4Data]

    stage1Data, rangeMin, rangeMax = N.rangeNormAll(stage1Data, -1, 1)
    stage2Data = [N.rangeNorm(d, rangeMin, rangeMax, -1, 1) for d in stage2Data]
    stage3Data = [N.rangeNorm(d, rangeMin, rangeMax, -1, 1) for d in stage3Data]
    stage4Data = [N.rangeNorm(d, rangeMin, rangeMax, -1, 1) for d in stage4Data]

    stage1Data = [MW.noOverLap(d, 128) for d in stage1Data]
    stage2Data = [MW.noOverLap(d, 128) for d in stage2Data]
    stage3Data = [MW.noOverLap(d, 128) for d in stage3Data]
    stage4Data = [MW.noOverLap(d, 128) for d in stage4Data]

    stage1Dataset = Dataset.SDHandler(stage1Data)
    stage2Dataset = Dataset.SDHandler(stage2Data)
    stage3Dataset = Dataset.SDHandler(stage3Data)
    stage4Dataset = Dataset.SDHandler(stage4Data)

    stage1DatasetTrain, stage1DatasetTest = Dataset.split(stage1Dataset, ratio=0.7, seed=19260817)
    stage2DatasetTrain, stage2DatasetTest = Dataset.split(stage2Dataset, ratio=0.7, seed=19260817)
    stage3DatasetTrain, stage3DatasetTest = Dataset.split(stage3Dataset, ratio=0.7, seed=19260817)
    stage4DatasetTrain, stage4DatasetTest = Dataset.split(stage4Dataset, ratio=0.7, seed=19260817)

    # stage2DatasetTest = Dataset.merge(stage1DatasetTest, stage2DatasetTest)
    # stage3DatasetTest = Dataset.merge(stage2DatasetTest, stage3DatasetTest)
    # stage4DatasetTest = Dataset.merge(stage3DatasetTest, stage4DatasetTest)

    for times in range(1):
        filePath = './result/model/dgr-vae-stdgcn/{}'.format(times)
        if not os.path.exists(filePath):
            os.makedirs(filePath)

        print("stage1 start")
        stage1model = STDGCN.STDGCN(18, 5, 5, WR603R.getAdjMatrix())
        # stage1model = stageTrain(stage1DatasetTrain, None, stage1model, epochs=300)
        stage1model.load_state_dict(torch.load(os.path.join(filePath, 'stage1.pkl')))
        stage1vae = CVAE(5)
        stage1vae = trainVAE(stage1DatasetTrain, stage1vae, None, 0, 5)
        print("stage1 end")
        print('stage1 data test correct rate: {:.2f}%'.format(stageTest(stage1DatasetTest, stage1model)))

        print("stage2 start")
        stage2model = expandModel(stage1model, 2)
        stage2model = stageTrain(stage2DatasetTrain, stage1vae, stage2model, 5, 2, epochs=100)
        stage2vae = expandVAE(stage1vae, 2)
        stage2vae = trainVAE(stage2DatasetTrain, stage2vae, stage1vae, 5, 2, 50)
        print("stage2 end")
        print('stage1 data test correct rate: {:.2f}%'.format(stageTest(stage1DatasetTest, stage2model)))
        print('stage2 data test correct rate: {:.2f}%'.format(stageTest(stage2DatasetTest, stage2model)))
        torch.save(stage2model.state_dict(), os.path.join(filePath, 'stage2.pkl'))

        print("stage3 start")
        stage3model = expandModel(stage2model, 2)
        stage3model = stageTrain(stage3DatasetTrain, stage2vae, stage3model, 7, 2, epochs=100)
        stage3vae = expandVAE(stage2vae, 2)
        stage3vae = trainVAE(stage3DatasetTrain, stage3vae, stage2vae, 7, 2, 50)
        print("stage3 end")
        print('stage1 data test correct rate: {:.2f}%'.format(stageTest(stage1DatasetTest, stage3model)))
        print('stage2 data test correct rate: {:.2f}%'.format(stageTest(stage2DatasetTest, stage3model)))
        print('stage3 data test correct rate: {:.2f}%'.format(stageTest(stage3DatasetTest, stage3model)))
        torch.save(stage3model.state_dict(), os.path.join(filePath, 'stage3.pkl'))

        print("stage4 start")
        stage4model = expandModel(stage3model, 2)
        stage4model = stageTrain(stage4DatasetTrain, stage3vae, stage4model, 9, 2, epochs=100)
        print("stage4 end")
        print('stage1 data test correct rate: {:.2f}%'.format(stageTest(stage1DatasetTest, stage4model)))
        print('stage2 data test correct rate: {:.2f}%'.format(stageTest(stage2DatasetTest, stage4model)))
        print('stage3 data test correct rate: {:.2f}%'.format(stageTest(stage3DatasetTest, stage4model)))
        print('stage4 data test correct rate: {:.2f}%'.format(stageTest(stage4DatasetTest, stage4model)))
        torch.save(stage4model.state_dict(), os.path.join(filePath, 'stage4.pkl'))
