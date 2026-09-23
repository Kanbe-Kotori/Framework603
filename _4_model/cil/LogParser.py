import sys
import re
from collections import defaultdict
import numpy as np


def parse():
    print("Input log, Ctrl+D to end")

    text = sys.stdin.read()
    stages = defaultdict(list)
    pattern = re.compile(r"(stage\d+) data test correct rate: ([\d.]+)%")

    for line in text.splitlines():
        match = pattern.search(line)
        if match:
            stage = match.group(1)
            value = float(match.group(2))
            stages[stage].append(value)

    for stage in sorted(stages.keys()):
        data = np.array(stages[stage])
        mean = data.mean()
        std = data.std()

        print(f"{stage}:")
        print(f"  avg = {mean:.2f}%")
        print(f"  std = {std:.2f}%")
        print()


if __name__ == "__main__":
    parse()
