import os
import re
import time

from openai import OpenAI
from numpy import ndarray

with open('key_silicon.txt', 'r', encoding='utf-8') as file:
    key = file.read()

silicon = OpenAI(
    api_key=key,
    base_url="https://api.siliconflow.cn/v1",
)

with open('prompting_v6.txt', 'r', encoding='utf-8') as file:
    prompt = file.read()

pearson = "(v1,v2)=0.80, (v1,v3)=0.75, (v1,v4)=0.69, (v1,u1)=0.69, (v1,u2)=0.70, (v1,u3)=0.71, (v1,u4)=0.71, (v1,i1)=0.46, (v1,i2)=0.25, (v1,i3)=0.40, (v1,i4)=0.50, (v1,ax)=0.07, (v1,ay)=-0.06, (v1,az)=0.21, (v1,wx)=0.07, (v1,wy)=0.21, (v1,wz)=-0.06, (v2,v3)=0.88, (v2,v4)=0.70, (v2,u1)=0.85, (v2,u2)=0.86, (v2,u3)=0.86, (v2,u4)=0.86, (v2,i1)=0.61, (v2,i2)=0.28, (v2,i3)=0.49, (v2,i4)=0.57, (v2,ax)=0.04, (v2,ay)=-0.02, (v2,az)=0.01, (v2,wx)=0.04, (v2,wy)=-0.05, (v2,wz)=-0.20, (v3,v4)=0.70, (v3,u1)=0.90, (v3,u2)=0.90, (v3,u3)=0.91, (v3,u4)=0.91, (v3,i1)=0.68, (v3,i2)=0.27, (v3,i3)=0.52, (v3,i4)=0.63, (v3,ax)=0.01, (v3,ay)=-0.01, (v3,az)=0.02, (v3,wx)=-0.01, (v3,wy)=-0.08, (v3,wz)=-0.23, (v4,u1)=0.83, (v4,u2)=0.84, (v4,u3)=0.84, (v4,u4)=0.83, (v4,i1)=0.55, (v4,i2)=0.24, (v4,i3)=0.55, (v4,i4)=0.58, (v4,ax)=0.05, (v4,ay)=0.03, (v4,az)=0.01, (v4,wx)=0.07, (v4,wy)=0.09, (v4,wz)=-0.15, (u1,u2)=1.00, (u1,u3)=1.00, (u1,u4)=1.00, (u1,i1)=0.79, (u1,i2)=0.33, (u1,i3)=0.68, (u1,i4)=0.77, (u1,ax)=0.01, (u1,ay)=0.06, (u1,az)=-0.02, (u1,wx)=0.01, (u1,wy)=-0.09, (u1,wz)=-0.25, (u2,u3)=1.00, (u2,u4)=1.00, (u2,i1)=0.78, (u2,i2)=0.32, (u2,i3)=0.68, (u2,i4)=0.76, (u2,ax)=0.01, (u2,ay)=0.06, (u2,az)=-0.02, (u2,wx)=0.01, (u2,wy)=-0.09, (u2,wz)=-0.24, (u3,u4)=1.00, (u3,i1)=0.77, (u3,i2)=0.29, (u3,i3)=0.69, (u3,i4)=0.77, (u3,ax)=0.00, (u3,ay)=0.06, (u3,az)=-0.03, (u3,wx)=0.01, (u3,wy)=-0.09, (u3,wz)=-0.25, (u4,i1)=0.78, (u4,i2)=0.30, (u4,i3)=0.68, (u4,i4)=0.77, (u4,ax)=0.00, (u4,ay)=0.06, (u4,az)=-0.02, (u4,wx)=0.01, (u4,wy)=-0.09, (u4,wz)=-0.25, (i1,i2)=0.23, (i1,i3)=0.60, (i1,i4)=0.73, (i1,ax)=-0.03, (i1,ay)=0.10, (i1,az)=0.06, (i1,wx)=0.03, (i1,wy)=-0.00, (i1,wz)=-0.26, (i2,i3)=0.06, (i2,i4)=0.04, (i2,ax)=0.06, (i2,ay)=-0.01, (i2,az)=-0.09, (i2,wx)=-0.15, (i2,wy)=-0.22, (i2,wz)=0.17, (i3,i4)=0.84, (i3,ax)=0.04, (i3,ay)=0.06, (i3,az)=-0.03, (i3,wx)=0.05, (i3,wy)=-0.03, (i3,wz)=-0.40, (i4,ax)=0.01, (i4,ay)=0.08, (i4,az)=0.09, (i4,wx)=0.08, (i4,wy)=0.04, (i4,wz)=-0.36, (ax,ay)=-0.06, (ax,az)=0.09, (ax,wx)=-0.06, (ax,wy)=-0.00, (ax,wz)=0.05, (ay,az)=-0.04, (ay,wx)=0.09, (ay,wy)=-0.11, (ay,wz)=-0.14, (az,wx)=0.28, (az,wy)=0.31, (az,wz)=-0.22, (wx,wy)=0.32, (wx,wz)=-0.43, (wy,wz)=-0.06"
reply = "[(v1, v2), (v1, v3), (v1, v4), (v1, u1), (v1, u2), (v1, u3), (v1, u4), (v1, i1), (v1, i2), (v1, i3), (v1, i4), (v1, ax), (v1, ay), (v1, az), (v1, wx), (v1, wy), (v1, wz), (v2, v3), (v2, v4), (v2, u1), (v2, u2), (v2, u3), (v2, u4), (v2, i1), (v2, i2), (v2, i3), (v2, i4), (v2, ax), (v2, ay), (v2, az), (v2, wx), (v2, wy), (v2, wz), (v3, v4), (v3, u1), (v3, u2), (v3, u3), (v3, u4), (v3, i1), (v3, i2), (v3, i3), (v3, i4), (v3, ax), (v3, ay), (v3, az), (v3, wx), (v3, wy), (v3, wz), (v4, u1), (v4, u2), (v4, u3), (v4, u4), (v4, i1), (v4, i2), (v4, i3), (v4, i4), (v4, ax), (v4, ay), (v4, az), (v4, wx), (v4, wy), (v4, wz), (u1, u2), (u1, u3), (u1, u4), (u1, i1), (u1, i2), (u1, i3), (u1, i4), (u1, ax), (u1, ay), (u1, az), (u1, wx), (u1, wy), (u1, wz), (u2, u3), (u2, u4), (u2, i1), (u2, i2), (u2, i3), (u2, i4), (u2, ax), (u2, ay), (u2, az), (u2, wx), (u2, wy), (u2, wz), (u3, u4), (u3, i1), (u3, i2), (u3, i3), (u3, i4), (u3, ax), (u3, ay), (u3, az), (u3, wx), (u3, wy), (u3, wz), (u4, i1), (u4, i2), (u4, i3), (u4, i4), (u4, ax), (u4, ay), (u4, az), (u4, wx), (u4, wy), (u4, wz), (i1, i2), (i1, i3), (i1, i4), (i1, ax), (i1, ay), (i1, az), (i1, wx), (i1, wy), (i1, wz), (i2, i3), (i2, i4), (i2, ax), (i2, ay), (i2, az), (i2, wx), (i2, wy), (i2, wz), (i3, i4), (i3, ax), (i3, ay), (i3, az), (i3, wx), (i3, wy), (i3, wz), (i4, ax), (i4, ay), (i4, az), (i4, wx), (i4, wy), (i4, wz), (ax, ay), (ax, az), (ax, wx), (ax, wy), (ax, wz), (ay, az), (ay, wx), (ay, wy), (ay, wz), (az, wx), (az, wy), (az, wz), (wx, wy), (wx, wz), (wy, wz)]"


def chat_silicon():
    completion = silicon.chat.completions.create(
        model="Qwen/Qwen2.5-7B-Instruct",
        max_tokens=4096,
        messages=[
            {
                "role": "system",
                "content": prompt
            },
            {
                "role": "user",
                "content": "The computed Pearson coefficients are as follows: {}".format(pearson)
            },
            {
                "role": "assistant",
                "content": reply
            },
            {
                "role": "user",
                "content": "Why did you give this result?"
            }
        ],
        temperature=0.1,
    )
    return completion.choices[0].message.content


if __name__ == '__main__':
    try:
        output = chat_silicon()
        print('chat output: ')
        print(output)
    except Exception as e:
        output = 'EXCEPTION: {}'.format(e)
        print('chat output: ')
        print(output)
