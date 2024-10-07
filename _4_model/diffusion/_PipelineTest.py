import os
import numpy
import _1_dataloading.WR2021DataManager as WR2021
import _2_preprocessing.GraphUtils as G
import _3_processing.dataset.Dataset1D as Dataset
import _4_model.diffusion.GenDataset as GenDataset
import _4_model.classifier.multichannel.DBL as DBL
import _5_sample_analysis.DTW as DTW
import _6_network_analysis.Accuracy as Acc
import _6_network_analysis.GAN_train_test as GANTrainTest


if __name__ == '__main__':
    trainData, evalData, testData = GenDataset.genWR2023DatasetRand()
    adjMatrix = G.degreeNorm(WR2021.getAdjMatrix())

    for testName in ['LN4k_M']:
        # GAN train / GAN test
        genSamples = []
        for faultType in range(1, 8):
            sampleDir = "./results/{}/sample/{}".format(testName, faultType)
            samplePath = os.path.join(sampleDir, 'samples.npy')
            genSample = numpy.load(samplePath)
            genSamples.append((genSample[:500], faultType))
        genDataset = Dataset.NdarrayHandler(genSamples)
        realDataset = Dataset.SDHandler(evalData)
        GANTrainTest.execute(genDataset, realDataset, DBL.CWCNN, 300)

        # fill
        baseDataset = []
        for d in trainData:
            if d.label == 0:
                baseDataset.append((numpy.array(d.data), 0))
        for d in evalData:
            baseDataset.append((numpy.array(d.data[:5]), d.label))
        baseDataset = Dataset.NdarrayHandler(baseDataset)

        for fillCount in [5, 15, 20, 45, 95, 245, 495]:  # [5, 15, 20, 45, 95, 245, 495]
            acc = []
            for times in range(10):
                genSamples = []
                for faultType in range(1, 8):
                    sampleDir = "./results/{}/sample/{}".format(testName, faultType)
                    samplePath = os.path.join(sampleDir, 'samples.npy')
                    genSample = numpy.load(samplePath)
                    numpy.random.shuffle(genSample)
                    genSamples.append((genSample[:fillCount], faultType))
                # for singleFaultData in trainData:
                #     faultType = singleFaultData.label
                #     if faultType == 0:
                #         continue
                #     genSamples.append((numpy.array(singleFaultData.data[:fillCount]), faultType))
                genDataset = Dataset.NdarrayHandler(genSamples)
                fullDataset = Dataset.merge(baseDataset, genDataset)
                testDataset = Dataset.SDHandler(testData)

                singleAcc = Acc.execute(fullDataset, testDataset, DBL.CWCNN(), 300)
                print(singleAcc)
                acc.append(singleAcc)
            print('fillCount {} result: {:.2f}'.format(fillCount, 100 * numpy.mean(acc)))

        # similarity
        for faultType in range(1, 8):
            sampleDir = "./results/{}/sample/{}".format(testName, faultType)
            samplePath = os.path.join(sampleDir, 'samples.npy')
            genSample = numpy.load(samplePath)
            realSample = next((x for x in evalData if x.label == faultType), None)
            realSample = numpy.array(realSample.data)
            print(DTW.compute(genSample, realSample))
