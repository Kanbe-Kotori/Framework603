import os
import re
import time

from openai import OpenAI
from numpy import ndarray

with open('key_silicon.txt', 'r', encoding='utf-8') as file:
    key = file.read()

kimi = OpenAI(
    api_key=key,
    base_url="https://api.moonshot.cn/v1",
)

aliyun_bailian = OpenAI(
    api_key=key,
    base_url="https://dashscope.aliyuncs.com/compatible-mode/v1",
)

doubao = OpenAI(
    api_key=key,
    base_url="https://ark.cn-beijing.volces.com/api/v3",
)

silicon = OpenAI(
    api_key=key,
    base_url="https://api.siliconflow.cn/v1",
)

with open('prompting_v6_mi.txt', 'r', encoding='utf-8') as file:
    prompt = file.read()


def edge2ndarray(edgeStr):
    nodes = ['v1', 'v2', 'v3', 'v4', 'u1', 'u2', 'u3', 'u4', 'i1', 'i2', 'i3', 'i4', 'ax', 'ay', 'az', 'wx', 'wy', 'wz']
    edgePairs = re.findall(r'\((\w+),\s*(\w+)\)', edgeStr)
    adjMatrix = numpy.zeros((len(nodes), len(nodes)), dtype=int)
    for x, y in edgePairs:
        try:
            xIdx = nodes.index(x)
            yIdx = nodes.index(y)
            adjMatrix[xIdx, yIdx] = 1
            adjMatrix[yIdx, xIdx] = 1
        except ValueError as e:
            print(f"Error: Node name not found: {e}")

    return adjMatrix


def matrix2str(matrix: ndarray):
    listSensor = ['v1', 'v2', 'v3', 'v4', 'u1', 'u2', 'u3', 'u4', 'i1', 'i2', 'i3', 'i4',
                  'ax', 'ay', 'az', 'wx', 'wy', 'wz']
    outStr = ''
    for i in range(17):
        for j in range(i+1, 18):
            outStr += '({},{})={:.2f}, '.format(listSensor[i], listSensor[j], matrix[i][j])
    return outStr[:-2]


def chat_kimi(pearson: str):
    completion = kimi.chat.completions.create(
        model="moonshot-v1-8k",
        max_tokens=1024,
        messages=[
            {
                "role": "system",
                "content": prompt
            },
            {
                "role": "user",
                "content": "The Pearson coefficient matrix is: {}".format(pearson)
            },
            {
                "role": "assistant",
                "content": "[(v1, v1),",
                "partial": True
            },
        ],
        # temperature=0.3,
    )
    return '[(v1, v1),' + completion.choices[0].message.content


def chat_bailian(pearson: str):
    completion = aliyun_bailian.chat.completions.create(
        model="deepseek-r1-distill-llama-70b",
        max_tokens=4096,
        messages=[
            {
                "role": "system",
                "content": prompt
            },
            {
                "role": "user",
                "content": "The Pearson coefficient matrix is: {}".format(pearson)
            }
        ],
        # temperature=0.3,
    )
    return completion.choices[0].message.content


def chat_doubao(pearson: str):
    completion = doubao.chat.completions.create(
        model="ep-20250108095825-t4ffw",
        max_tokens=4096,
        messages=[
            {
                "role": "system",
                "content": prompt
            },
            {
                "role": "user",
                "content": "The Pearson coefficient matrix is: {}".format(pearson)
            },
            {
                "role": "assistant",
                "content": "[(v1, v1),",
                "partial": True
            },
        ],
        # temperature=0.3,
    )
    return "[(v1, v1)," + completion.choices[0].message.content


def chat_silicon(pearson: str):
    completion = silicon.chat.completions.create(
        model="Qwen/Qwen2.5-7B-Instruct",  # Qwen/Qwen2.5-7B-Instruct, deepseek-ai/DeepSeek-V3
        max_tokens=4096,
        messages=[
            {
                "role": "system",
                "content": prompt
            },
            {
                "role": "user",
                "content": "The computed Pearson coefficients are as follows: {}".format(pearson)
            }
        ],
        temperature=0.1,
    )
    return completion.choices[0].message.content


if __name__ == '__main__':
    import _1_dataloading.WR603ADataManager as WR603A
    import _2_preprocessing.Normalization as N
    import _2_preprocessing.MovingWindow as MW
    import _3_processing.Correlation as C
    import numpy

    fullData = [WR603A.serialize(data) for data in WR603A.readAll()]
    normalizedData, _ = N.scaleNormAll(fullData)

    trainSamples = [MW.noOverLap(nData, 128, 0, 0.7) for nData in normalizedData]
    testSamples = [MW.noOverLap(nData, 128, 0.7, 1) for nData in normalizedData]

    for samples in trainSamples:
        filePath = 'llm_output/silicon-Qwen2.5-7B-Instruct-prompt-v6-mi/prior'
        if not os.path.exists(filePath):
            os.makedirs(filePath)
        fileName = filePath + '/train_{}_temp.txt'.format(samples.label)
        for idx, data in enumerate(samples.data):
            if samples.label != 5: continue
            if idx not in [696, 713, 727, 733, 734, 742, 744, 749, 753, 755, 762, 764, 769, 772, 774, 777, 778, 781, 784, 786, 787, 789, 791, 793, 794, 795]: continue
            try:
                print('requesting label {} idx {}...'.format(samples.label, idx))
                pearson = C.pearson(data)
                mi = C.mi(data, n_neighbors=3)
                pStr = matrix2str(pearson)
                mStr = matrix2str(mi)
                allStr = "pearson:\n{}\nmutual information:\n{}".format(pStr, mStr)
                print('chat input: ')
                print(allStr)
                output = chat_silicon(pStr)
                print('chat output: ')
                print(output)
                with open(fileName, 'a', encoding='utf-8') as file:
                    file.write('{}:\n'.format(idx))
                    file.write(output + '\n')
                # time.sleep(10)
            except Exception as e:
                output = 'EXCEPTION: {}'.format(e)
                print('chat output: ')
                print(output)
                with open(fileName, 'a', encoding='utf-8') as file:
                    file.write('{}:\n'.format(idx))
                    file.write(output + '\n')
                continue

    # import seaborn as sns
    # import matplotlib.pyplot as plt
    # plt.figure(figsize=(10, 8))
    # sns.heatmap(edge2ndarray(output), annot=False, cmap='gray', cbar=False, square=True)
    # plt.show()
