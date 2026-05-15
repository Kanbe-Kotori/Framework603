import os
import torch

import _1_dataloading.WR603RDataManager as WR603R
import _2_preprocessing.Normalization as N
import _2_preprocessing.MovingWindow as MW
import _2_preprocessing.Difference as D
import _2_preprocessing.GraphUtils as G
import _3_processing.dataset.Dataset1D as Dataset
import _4_model.classifier.multichannel.STDGCN as STDGCN
import _4_model.cil.Common as Common


GPU: bool = torch.cuda.is_available()


def stageTrain_Joint(dataset: Dataset.Dataset1D, model: torch.nn.Module, epochs: int = 300, lr=0.001):
    print(dataset.count())
    dataloader = dataset.getLoader(64)
    model.train()

    ceLoss = torch.nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=5e-4)
    scheduler = torch.optim.lr_scheduler.MultiStepLR(optimizer, [int(epochs*0.25), int(epochs*0.5), int(epochs*0.75)], gamma=0.5)

    if GPU:
        model.cuda()
        ceLoss.cuda()

    for epoch in range(1, epochs+1):
        correctCount, lossCount = 0, 0
        for (feature, label) in dataloader:
            if GPU:
                (feature, label) = (feature.cuda(), label.cuda())
            optimizer.zero_grad()
            predict = model(feature)
            loss = ceLoss(predict, label)

            loss.backward()
            optimizer.step()
            (_, outputType) = torch.max(predict.data, 1)
            correctCount += torch.eq(outputType, label).sum().item()
            lossCount += loss.item()
        if epoch % 10 == 0:
            print('epoch {} correct rate: {:.2f}%'.format(epoch, 100 * correctCount / len(dataset)))
            print('loss: {:.3f}'.format(lossCount))
        scheduler.step()

    return model


if __name__ == '__main__':
    stage1DataRaw = WR603R.labeledFault(["normal", "falan", "gunziguding", "gunzimosun", "gunziqueshi"], 0)
    stage2DataRaw = WR603R.labeledFault(["tanhuang2", "xuangua"], 0)
    stage3DataRaw = WR603R.labeledFault(["gunzikasi_rightback", "gunziqueshi_rightback"], 0)
    stage4DataRaw = WR603R.labeledFault(["falan_2mm", "tanhuang"], 0)

    stage1Data = [WR603R.serialize(d) for d in stage1DataRaw]
    stage2Data = [WR603R.serialize(d) for d in stage1DataRaw + stage2DataRaw]
    stage3Data = [WR603R.serialize(d) for d in stage1DataRaw + stage2DataRaw + stage3DataRaw]
    stage4Data = [WR603R.serialize(d) for d in stage1DataRaw + stage2DataRaw + stage3DataRaw + stage4DataRaw]

    stage1Data, _, _ = N.rangeNormAll(stage1Data, -1, 1)
    stage2Data, _, _ = N.rangeNormAll(stage2Data, -1, 1)
    stage3Data, _, _ = N.rangeNormAll(stage3Data, -1, 1)
    stage4Data, _, _ = N.rangeNormAll(stage4Data, -1, 1)

    stage1Data = [D.nOrderDiff(MW.noOverLap(d, 128), 4) for d in stage1Data]
    stage2Data = [D.nOrderDiff(MW.noOverLap(d, 128), 4) for d in stage2Data]
    stage3Data = [D.nOrderDiff(MW.noOverLap(d, 128), 4) for d in stage3Data]
    stage4Data = [D.nOrderDiff(MW.noOverLap(d, 128), 4) for d in stage4Data]

    stage1Dataset = Dataset.SDHandler(stage1Data)
    stage2Dataset = Dataset.SDHandler(stage2Data)
    stage3Dataset = Dataset.SDHandler(stage3Data)
    stage4Dataset = Dataset.SDHandler(stage4Data)

    stage1DatasetTrain, stage1DatasetTest = Dataset.split(stage1Dataset, ratio=0.7, seed=19260817)
    stage2DatasetTrain, stage2DatasetTest = Dataset.split(stage2Dataset, ratio=0.7, seed=19260817)
    stage3DatasetTrain, stage3DatasetTest = Dataset.split(stage3Dataset, ratio=0.7, seed=19260817)
    stage4DatasetTrain, stage4DatasetTest = Dataset.split(stage4Dataset, ratio=0.7, seed=19260817)

    loadFromFile: bool = True

    for times in range(10):
        print(times)
        filePath = './result/model/joint-stdgcn/{}'.format(times)
        if not os.path.exists(filePath):
            os.makedirs(filePath)

        print("stage1 start")
        stage1model = STDGCN.STDGCN(18, 5, 5, G.degreeNorm(WR603R.getAdjMatrix()))
        if loadFromFile:
            stage1model.load_state_dict(torch.load(os.path.join(filePath, 'stage1.pkl')))
            if GPU:
                stage1model.cuda()
        else:
            stage1model = stageTrain_Joint(stage1DatasetTrain, stage1model, epochs=300)
        print("stage1 end")
        print('stage1 data test correct rate: {:.2f}%'.format(Common.stageTest(stage1DatasetTest, stage1model)))
        if not loadFromFile:
            torch.save(stage1model.state_dict(), os.path.join(filePath, 'stage1.pkl'))

        print("stage2 start")
        stage2model = STDGCN.STDGCN(18, 5, 7, G.degreeNorm(WR603R.getAdjMatrix()))
        if loadFromFile:
            stage2model.load_state_dict(torch.load(os.path.join(filePath, 'stage2.pkl')))
            if GPU:
                stage2model.cuda()
        else:
            stage2model = stageTrain_Joint(stage2DatasetTrain, stage2model, epochs=300)
        print("stage2 end")
        print('stage2 data test correct rate: {:.2f}%'.format(Common.stageTest(stage2DatasetTest, stage2model)))
        if not loadFromFile:
            torch.save(stage2model.state_dict(), os.path.join(filePath, 'stage2.pkl'))

        print("stage3 start")
        stage3model = STDGCN.STDGCN(18, 5, 9, G.degreeNorm(WR603R.getAdjMatrix()))
        if loadFromFile:
            stage3model.load_state_dict(torch.load(os.path.join(filePath, 'stage3.pkl')))
            if GPU:
                stage3model.cuda()
        else:
            stage3model = stageTrain_Joint(stage3DatasetTrain, stage3model, epochs=300)
        print("stage3 end")
        print('stage3 data test correct rate: {:.2f}%'.format(Common.stageTest(stage3DatasetTest, stage3model)))
        if not loadFromFile:
            torch.save(stage3model.state_dict(), os.path.join(filePath, 'stage3.pkl'))

        print("stage4 start")
        stage4model = STDGCN.STDGCN(18, 5, 11, G.degreeNorm(WR603R.getAdjMatrix()))
        if loadFromFile:
            stage4model.load_state_dict(torch.load(os.path.join(filePath, 'stage4.pkl')))
            if GPU:
                stage4model.cuda()
        else:
            stage4model = stageTrain_Joint(stage4DatasetTrain, stage4model, epochs=300)
        print("stage4 end")
        print('stage4 data test correct rate: {:.2f}%'.format(Common.stageTest(stage4DatasetTest, stage4model)))
        if not loadFromFile:
            torch.save(stage4model.state_dict(), os.path.join(filePath, 'stage4.pkl'))


