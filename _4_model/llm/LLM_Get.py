import os
import re

from openai import OpenAI
from numpy import ndarray

with open('key_silicon.txt', 'r', encoding='utf-8') as file:
    key = file.read()

kimi = OpenAI(
    api_key=key,
    base_url="https://api.moonshot.cn/v1",
)

qwen = OpenAI(
    api_key=key,
    base_url="https://dashscope.aliyuncs.com/compatible-mode/v1",
)

doubao = OpenAI(
    api_key=key,
    base_url="https://ark.cn-beijing.volces.com/api/v3",
)

deepseek_silicon = OpenAI(
    api_key=key,
    base_url="https://api.siliconflow.cn/v1",
)

deepseek_aliyun = OpenAI(
    api_key=key,
    base_url="https://dashscope.aliyuncs.com/compatible-mode/v1",
)

prompting = \
"""
You are a professional robotics engineer tasked with diagnosing faults based on operational data from a Mecanum-wheeled robot. The robot's data consists of 18 channels:
Wheel Speeds: v1,v2,v3,v4 (speeds of the four wheels)
Wheel Voltages: u1,u2,u3,u4 (voltages across the four wheels)
Wheel Currents: i1,i2,i3,i4 (currents through the four wheels)
Accelerations: ax,ay,az (acceleration along the x, y, and z axes)
Angular Velocities: wx,wy,wz (angular velocities around the x, y, and z axes)

Your task is to generate an edge connection graph between these channels based on:
The prior knowledge of Mecanum-wheeled robots, which includes the physical relationships and expected dependencies between the channels (e.g., the relationship between wheel speeds and currents, or between accelerations and angular velocities).
The Pearson correlation coefficient matrix between the channels, which quantifies the statistical relationship between them.

Graph requirements:
Each channel will be represented as a node.
The graph should be undirected.
Include self-loops for each node (e.g., (v1, v1)).
Use a fusion strategy that combines both prior knowledge and Pearson correlation to decide if an edge should exist between two channels.
High Pearson correlation values (close to +1 or -1) do not necessarily guarantee an edge; the edge decision should also consider if the correlation aligns with the expected physical behavior from prior knowledge.
Ensure the graph remains as sparse as possible, only including the most significant relationships.

Prior Knowledge of Mecanum-Wheeled Robots:
Diagonal Wheel Correlations: The wheels on opposite corners of the robot (e.g., v1 and v3, v2 and v4) are typically highly correlated due to the geometry and motion constraints of the Mecanum drive system.
Wheel Speed, Voltage, and Current Dependencies: Each wheel's speed (v1, v2, v3, v4) is directly related to the voltage (u1, u2, u3, u4) and current (i1, i2, i3, i4) applied to the motor. Therefore, these variables within each wheel should show strong internal correlations.
Independent Drive for Each Wheel: The four wheels are independently driven, meaning that the voltage, current, and speed of one wheel (e.g., v1, u1, i1) should not have a direct correlation with the different types of sensors (voltage, current, or speed) on other wheels. For example, the speed (v1) of one wheel should not be directly correlated with the voltage (u2) or current (i2) of another wheel. Therefore, there should be no significant edges between the different types of sensors across distinct wheels (e.g., no edge between v1 and u2, or between i1 and v3).
Relationship Between Wheel Speeds and Robot's IMU data: The four wheel speeds (v1, v2, v3, v4) influence the robot's acceleration along the x (ax) and y (ay) axes, and angular velocity around the z-axis (wz) according to Mecanum drive kinematics. Therefore, there is an expected dependency between wheel speeds and these sensors.

Final Output:
Only output a single line containing the list of edges in the graph, without any explanations or additional commentary.
Format: [(v1, v1), ...]
"""


promptingV2 = \
"""
You are a robotics engineer diagnosing faults from operational data of a Mecanum-wheeled robot. The data includes 18 channels:

Wheel Speeds: v1, v2, v3, v4
Wheel Voltages: u1, u2, u3, u4
Wheel Currents: i1, i2, i3, i4
Accelerations: ax, ay, az
Angular Velocities: wx, wy, wz

Task: Generate an undirected edge connection graph based on:
Prior Knowledge of Mecanum-wheeled robots and their physical relationships.
Pearson Correlation Matrix quantifying statistical relationships.

Graph Requirements:
Each channel is a node.
Include self-loops (e.g., (v1, v1)).
Use a fusion strategy that combines prior knowledge and Pearson correlation for edge creation.
High correlation alone (close to +1 or -1) does not guarantee an edge. Physical behavior must also align.
The graph should remain sparse, including only significant relationships.

Prior Knowledge:
Diagonal Wheel Correlations: Opposite wheels (e.g., v1 and v3, v2 and v4) are highly correlated due to the nature of Mecanum-wheels, but neighboring wheels are sometimes correlated as well (e.g., v1 and v2, v1 and v4).
Wheel Speed, Voltage, and Current Dependencies: Speeds (v1, v2, v3, v4) are directly related to their corresponding voltages (u1, u2, u3, u4) and currents (i1, i2, i3, i4).
Independent Drive: No direct correlation between sensors across different wheels (e.g., no correlation between v1 and u2, or i1 and v3).
Wheel Speeds & IMU Data: Wheel speeds influence accelerations (ax, ay) and angular velocity (wz), creating expected dependencies.

Output:
Only output a single line containing the list of edges in the graph, without any explanations or additional commentary.
Format(As an example only, some edges may not be present): [(v1, v1), (v1, v2), ...]
"""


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


def pearson2str(pearson: ndarray):
    listSensor = ['v1', 'v2', 'v3', 'v4', 'u1', 'u2', 'u3', 'u4', 'i1', 'i2', 'i3', 'i4',
                  'ax', 'ay', 'az', 'wx', 'wy', 'wz']
    pStr = ''
    for i in range(17):
        for j in range(i+1, 18):
            pStr += '({},{})={:.2f}, '.format(listSensor[i], listSensor[j], pearson[i][j])
    return pStr[:-2]


def chat_kimi(pearson: str):
    completion = kimi.chat.completions.create(
        model="moonshot-v1-8k",
        max_tokens=1024,
        messages=[
            {
                "role": "system",
                "content": prompting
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


def chat_qwen(pearson: str):
    completion = qwen.chat.completions.create(
        model="qwen2.5-3b-instruct",
        max_tokens=4096,
        messages=[
            {
                "role": "system",
                "content": promptingV2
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
                "content": prompting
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


def chat_deepseek(pearson: str):
    completion = deepseek_silicon.chat.completions.create(
        model="deepseek-ai/DeepSeek-V3",
        max_tokens=4096,
        messages=[
            {
                "role": "system",
                "content": promptingV2
            },
            {
                "role": "user",
                "content": "The Pearson coefficient matrix is: {}".format(pearson)
            }
        ],
        # temperature=0.3,
    )
    # return "[(v1, v1)," + completion.choices[0].message.content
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
        filePath = './llm_output/silicon_deepseekv3/prior'
        if not os.path.exists(filePath):
            os.makedirs(filePath)
        fileName = filePath + '/train_{}.txt'.format(samples.label)
        for idx, data in enumerate(samples.data):
            try:
                print('requesting label {} idx {}...'.format(samples.label, idx))
                pearson = C.pearson(data)
                pStr = pearson2str(pearson)
                print('chat input: ')
                print(pStr)
                output = chat_deepseek(pStr)
                print('chat output: ')
                print(output)
                with open(fileName, 'a', encoding='utf-8') as file:
                    file.write('{}:\n'.format(idx))
                    file.write(output + '\n')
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
