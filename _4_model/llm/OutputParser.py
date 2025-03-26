import os
import re
import numpy as np

listSensor = ['v1', 'v2', 'v3', 'v4', 'u1', 'u2', 'u3', 'u4', 'i1', 'i2', 'i3', 'i4', 'ax', 'ay', 'az', 'wx', 'wy', 'wz']
sensorIdx = {node: idx for idx, node in enumerate(listSensor)}
regex = r'\[\s*\(([^,]+),\s*([^\)]+)\)\s*(?:,\s*\(([^,]+),\s*([^\)]+)\))*\s*\]'


def parseAdj(adjStr):
    """
    :param adjStr: adjacency string
    :return: a list of tuples of (node1, node2)
    """
    adjStr = adjStr.replace("'", "")
    adjacency_list = []
    matches = re.findall(r'\(([^,]+),\s*([^\)]+)\)', adjStr)
    for match in matches:
        node1, node2 = match
        if node1 not in sensorIdx or node2 not in sensorIdx:
            raise ValueError(f"Invalid node types: ({node1}, {node2})")
        adjacency_list.append((sensorIdx[node1], sensorIdx[node2]))
    return adjacency_list


def readTxt(_filePath):
    listAllAdj = []
    prevIdx = -1

    with open(_filePath, 'r', encoding='utf-8') as f:
        lines = f.readlines()

        i = 0
        while i < len(lines):
            line = lines[i].strip()
            if not line:  # Empty line
                i += 1
                continue

            try:
                currIdx = int(line.split(":")[0].strip())
            except ValueError:
                raise ValueError(f"Invalid index found in the line: {line}")
            if currIdx != prevIdx + 1:
                raise ValueError(f"Index error: Expected {prevIdx + 1} but found {currIdx}.")
            prevIdx = currIdx

            if len(lines) < i:
                raise ValueError(f"Missing adjacency list after index {currIdx}")
            adjStr = lines[i + 1].strip()
            if 'Error' in adjStr:
                raise ValueError(f"API error in index {currIdx}")
            try:
                adjList = parseAdj(adjStr)
            except ValueError as e:
                raise ValueError(f"Error processing adjacency list in index {currIdx}: {adjStr} \n {e}")

            # matrix = np.zeros((18, 18), dtype=int)
            matrix = np.eye(18, dtype=int)
            for node1, node2 in adjList:
                matrix[node1, node2] = 1
                matrix[node2, node1] = 1
            listAllAdj.append(matrix)

            i += 2

    return np.array(listAllAdj)


if __name__ == "__main__":
    parentPath = './llm_output/silicon-Qwen2.5-7B-Instruct-prompt-v1c/no_prior'
    txtFiles = [f for f in os.listdir(parentPath) if f.endswith('.txt')]

    for file in txtFiles:
        if 'prompt' in file:
            continue
        filePath = os.path.join(parentPath, file)
        try:
            allAdj = readTxt(filePath)
            savePath = os.path.join(parentPath, f"{os.path.splitext(file)[0]}.npy")
            np.save(savePath, allAdj)
            print(f"parse finish: {file}, saved as: {savePath}")
        except ValueError as e:
            print(f"error in parsing {file}:\n {e}")
        print('----------')
