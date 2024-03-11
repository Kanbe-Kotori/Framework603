import os
import numpy
import torch
import _4_model.ssl.SSMN.SSMNModel as SSMNModel


def semi_sample_task(task, taskU, way, shot, numU, dataLen, inChannel=1, shuffle_nc=None):
    # assert tasks.shape[1] >= shot * 2
    numSup = numQuery = shot
    task = torch.tensor(task)
    task = task.reshape(task.shape[0], task.shape[1], inChannel, dataLen)
    taskU = torch.tensor(taskU)
    taskU = taskU.reshape(taskU.shape[0], taskU.shape[1], inChannel, dataLen)

    if shuffle_nc is None:
        shuffle_nc = torch.randperm(task.shape[0])[:way]  # training
    support = torch.zeros([way, numSup, inChannel, dataLen])
    query = torch.zeros([way, numQuery, inChannel, dataLen])
    unlabel = torch.zeros([way, numU, inChannel, dataLen])

    for i, cls in enumerate(shuffle_nc):
        selected = torch.randperm(task.shape[1])[:numSup + numQuery]  # 0:10
        support[i] = task[cls, selected[:numSup]]
        query[i] = task[cls, selected[numSup:numSup + numQuery]]
        selected = torch.randperm(taskU.shape[1])[:numU]  # 0:5
        unlabel[i] = taskU[cls, selected]
    support, query, unlabel = support.cuda(), query.cuda(), unlabel.cuda()
    return support.float(), query.float(), unlabel.float(), shuffle_nc


def train(model: SSMNModel.SSProto, trainData, trainDataU, shot, numUnlabeled, savePath, faultType=10):
    model.cuda()
    model.apply(SSMNModel.weights_init)

    optimSGD = torch.optim.SGD(model.parameters(), lr=0.1, momentum=0.99)
    optimAdam = torch.optim.Adam(model.parameters(), lr=1e-3)
    scheduler = torch.optim.lr_scheduler.ExponentialLR(optimSGD, gamma=0.96)
    optimCur = optimSGD
    skipLoss = 0.01

    # ------ data -------
    print("---------------------Training----------------------\n")
    avg_ls = torch.zeros([30]).cuda()
    listLoss = []
    opt_flag = False

    for epoch in range(1, 101):
        for batch in range(1, 31):
            model.train()
            support, query, unlabel, _ = semi_sample_task(
                task=trainData, taskU=trainDataU, way=faultType,
                shot=shot, numU=numUnlabeled, dataLen=512, inChannel=1, shuffle_nc=None
            )

            optimCur.zero_grad()
            loss, resultDict, _ = model(faultType, support, unlabel, query)
            # if not numpy.isnan(loss.item()):
            loss.backward()
            optimCur.step()
            lossTrain, accTrain = resultDict['loss'], resultDict['acc']

            avg_ls[batch-1] = lossTrain
            listLoss.append(lossTrain)

            if batch % 10 == 0:
                print('[{}/{}][{}/{}] loss: {:.6f} acc: {:.6f}'.format(
                    epoch, 100, batch, 30, lossTrain, accTrain))

        scheduler.step()
        ls_ = torch.mean(avg_ls).cpu().item()
        if ls_ < skipLoss and opt_flag is False:
            optimCur = optimAdam
            print(f'\nAvgLoss {ls_:.4f}\tOptimizer: SGD ==> Adam\n')
            opt_flag = True
        else:
            print(f'[{epoch}/100] avg_loss: {ls_:.4f}\n')

        if ls_ < 0.5 * 1e-4:  # 1e-4 = when to stop
            print('[ep %d] => loss = %.8f < %f' % (epoch + 1, ls_, 1e-4))
            break

    print('train finished!')
    if not os.path.exists(os.path.dirname(savePath)):
        os.makedirs(os.path.dirname(savePath))
    torch.save(model.state_dict(), savePath)
    print('This model saved at', savePath)

    # print(listLoss)


def eval(model: SSMNModel.SSProto, testData, testDataU, shot, numUnlabeled, modelPath, faultType=10):
    # ------ data -------
    model.load_state_dict(torch.load(modelPath))
    model.cuda()
    model.eval()

    counter = 0
    avg_acc = []
    avg_loss = []

    for epoch in range(2):
        acc_avg_ep = []
        loss_avg_ep = []
        for batch in range(1, 201):
            supportT, queryT, unlabelT, _ = semi_sample_task(
                task=testData, taskU=testDataU, way=faultType,
                shot=shot, numU=numUnlabeled, dataLen=512, inChannel=1, shuffle_nc=None
            )

            cm = True if (batch + 1) % 10 == 0 else False
            with torch.no_grad():
                _, tar_ls_ac, h_q_t = model(faultType, supportT, unlabelT, queryT, cm=cm)

            ls, ac = tar_ls_ac['loss'], tar_ls_ac['acc']
            acc_avg_ep.append(ac)
            loss_avg_ep.append(ls)

            if (batch + 1) % 100 == 0:
                print(f'[{epoch + 1}/2][{batch}/200]\t'
                      f'avg_loss: {numpy.mean(loss_avg_ep):.8f}\t'
                      f'avg_acc:{numpy.mean(acc_avg_ep):.8f}')

            counter += 1
        avg_acc.append(numpy.mean(acc_avg_ep))
        avg_loss.append(numpy.mean(loss_avg_ep))
        print('[{}/{}]\tavg_loss: {:.6f}\tavg_acc: {:.4f}'.
              format(epoch + 1, 2, avg_loss[-1], avg_acc[-1]))
    avg_acc = numpy.mean(avg_acc)
    avg_loss = numpy.mean(avg_loss)
    print('\n------------------------Average Test Result----------------------------')
    print(f'Average Loss: {avg_loss:.6f}'
          f'\tAverage Accuracy: {avg_acc:.4f}\n')


if __name__ == '__main__':
    import _1_dataloading.CWRUDataManager as CWRU
    import _1_dataloading.PT500DataManager as PT500
    import _2_preprocessing.MovingWindow as M
    import _2_preprocessing.GaussianNoise as G

    # allData = [CWRU.serializeDE(cwru) for cwru in CWRU.general12kSet(load=1)]
    allData = [PT500.serialize(pt500) for pt500 in PT500.genericSet(1600)]

    # for noise in [6, 3, 0, -3, -6]:
    #     noiseSeed = 19260817
    #     noisyData = [G.additiveGaussian(data, noise, seed=noiseSeed) for data in allData]

    num = 6
    dataLabeled, dataUnlabeled = [[] for _ in range(num)], [[] for _ in range(num)]
    dataLabeledT, dataUnlabeledT = [[] for _ in range(num)], [[] for _ in range(num)]
    for singleFaultData in allData:
        dataTrain = M.fixedNumber(singleFaultData, 512, 800, 0, 0.8)
        dataLabeled[singleFaultData.label] += [data for data in dataTrain.data[:20]]
        dataUnlabeled[singleFaultData.label] += [data for data in dataTrain.data[20:]]

        dataTest = M.fixedNumber(singleFaultData, 512, 200, 0.8, 1)
        dataLabeledT[singleFaultData.label] += [data for data in dataTest.data[:10]]
        dataUnlabeledT[singleFaultData.label] += [data for data in dataTest.data[10:]]

    for times in range(10):
        print('times {}'.format(times))
        ssmnModel = SSMNModel.SSProto(512)

        train(ssmnModel, dataLabeled, dataUnlabeled, 5, 5, './result/PT500/20/{}.pkl'.format(times), 6)
        # eval(ssmnModel, dataLabeledT, dataUnlabeledT, 5, 5, './result/PT500/20/{}.pkl'.format(times), 6)
