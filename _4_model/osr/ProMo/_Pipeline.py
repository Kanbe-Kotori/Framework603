import os
import numpy
import torch
import torch.nn as nn
from sklearn.metrics import roc_auc_score
from scipy.stats import weibull_min

import Models as Models
import _1_dataloading.WR2021DataManager as WR2021
import _2_preprocessing.Normalization as N
import _2_preprocessing.MovingWindow as MW
import _3_processing.dataset.Dataset1D as Dataset

GPU: bool = torch.cuda.is_available()


def train(_trainDataset, saveModel=True):
    dataloader = _trainDataset.getLoader(64)

    # _model = Models.BWCNN()
    _model = Models.BWCNN_LA(18, 6)
    optimizer = torch.optim.Adam(_model.parameters())
    costFunc = nn.CrossEntropyLoss(reduction='mean')

    if GPU:
        _model.cuda(1)
        costFunc.cuda(1)

    for epoch in range(1, 1001):
        _model.train()
        listL1, listL2 = [], []
        correctCount = 0
        for (feature, label) in dataloader:
            if GPU:
                (feature, label) = (feature.cuda(1), label.cuda(1))
            optimizer.zero_grad()

            _model.eval()
            logits = _model(feature)
            kl = _model.kl_losses * 1e-6
            # ls = costFunc(logits, label)
            ls = torch.tensor(0.).cuda(1)
            for i in range(3):
                ls += costFunc(logits[i], label) / 3
            listL1.append(kl.item())
            listL2.append(ls.item())

            logit = torch.stack(logits, dim=0).mean(dim=0)
            (_, outputType) = torch.max(logit.data, 1)
            correctCount += torch.eq(outputType, label).sum().item()

            _model.train()
            loss = ls + kl
            loss.backward()
            optimizer.step()
            optimizer.zero_grad()

        meanL1, meanL2 = numpy.mean(listL1), numpy.mean(listL2)
        # if epoch % 500 == 0:
        #     print('epoch {} correct rate: {:.2f}%'.format(epoch, 100 * correctCount / len(_trainDataset)))
        #     print('Mean Loss: {:.3f} + {:.3f}'.format(meanL1, meanL2))
        if epoch % 200 == 0:
        #     print('epoch {}'.format(epoch))
            calcAUC(_model, testDataset, unseenDataset)

    if saveModel:
        path = './result/model/{}/'.format(unseenClass)
        if not os.path.exists(path):
            os.makedirs(path)
        torch.save(_model.state_dict(), path + 'promo_{}.pkl'.format(times))

    return _model

def get_nusa_score(W, feats):
    proj = torch.mm((torch.mm(W.T, torch.inverse(torch.mm(W, W.T)))), W)
    proj_x = torch.mm(feats, proj)  # (None, m1)x(m1, m1)
    score = torch.norm(proj_x, p=2, dim=1) / torch.norm(feats, p=2, dim=1)
    return score.cpu().detach().numpy()


def calcAUC(_model, _tDataset1, _tDataset2):
    _model.eval()

    allTestDataset = Dataset.merge(_tDataset1, _tDataset2)
    _dataloader = allTestDataset.getLoader(64)

    labels, scores = [], []
    feats = []
    weights = [], [], []
    # weight = []
    for (feature, label) in _dataloader:
        labels.append(label)
        if GPU:
            feature = feature.cuda(1)
        logit = _model(feature)
        feats.append(_model.features)
        # weight.append([_model.classifier.weight, _model.classifier.bias])
        for i in range(3):
            weights[i].append([_model.classifiers[i].weight, _model.classifiers[i].bias])

    for i in range(len(feats)):
        # score = get_nusa_score(weight[i][0][0], feats[i])
        score = 0.
        for j in range(3):
            score += get_nusa_score(weights[j][i][0][0], feats[i][j]) / 3
        scores.append(score)
    scores = numpy.concatenate(scores, 0)

    labels = torch.cat(labels).numpy()
    labels01 = numpy.where(labels == unseenClass, 1, 0)

    # labels0 = numpy.where(labels == unseenClass)[0]
    # labels1 = numpy.where(labels != unseenClass)[0]
    # print('open scores: {}'.format(numpy.mean(scores[labels0], axis=0)))
    # print('close scores: {}'.format(numpy.mean(scores[labels1], axis=0)))

    testAuc = roc_auc_score(labels01, scores)
    print('auc: {}'.format(testAuc))
    return testAuc


if __name__ == "__main__":
    for unseenClass in range(1, 6):
        print(unseenClass)
        # unseenClass = 2
        seenClass = list(range(6))
        seenClass.remove(unseenClass)

        # Load WR2021 dataset
        seenData = [WR2021.serialize(data) for data in WR2021.labeledFault(seenClass)]
        unseenData = WR2021.serialize(WR2021.labeledFault(unseenClass)[0])

        seenData, dataMin, dataMax = N.rangeNormAll(seenData, -1, 1)
        unseenData = N.rangeNorm(unseenData, dataMin, dataMax, -1, 1)

        seenData = [MW.noOverLap(nData, 100) for nData in seenData]
        unseenData = MW.noOverLap(unseenData, 100)

        seenDataset = Dataset.SDHandler(seenData)
        trainDataset, testDataset = Dataset.split(seenDataset, 0.7, seed=19260817)
        unseenDataset = Dataset.SDHandler([unseenData])
        _, unseenDataset = Dataset.split(unseenDataset, 0.7, seed=19260817)

        # OR
        # path = '../../../_0_rawdata/WR2021_4090dataset_backup/{}/'.format(unseenClass)
        # trainDataset = Dataset.load(path + 'dataset_train.pkl')
        # testDataset = Dataset.load(path + 'dataset_test.pkl')
        # unseenDataset = Dataset.load(path + 'dataset_unseen.pkl')
        # _, unseenDataset = Dataset.split(unseenDataset, 0.7, seed=19260817)

        print(trainDataset.count())
        print(testDataset.count())
        print(unseenDataset.count())

        # Step 1
        for times in range(10):
            # print(times)
            # model = train(trainDataset, saveModel=True)
            # or
            model = Models.BWCNN_LA(18, 6)
            model.load_state_dict(torch.load('./result/model/{}/promo_{}.pkl'.format(unseenClass, times)))
            model.cuda(1)
            calcAUC(model, testDataset, unseenDataset)
        # times = 0
        # train(trainDataset, saveModel=False)
