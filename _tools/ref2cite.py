import re


def replace_ref_with_cite(text):
    return re.sub(r'\[([^\[\]]+)\]', r'\\cite{\1}', text)


if __name__ == "__main__":
    try:
        text = input("请输入文本（回车结束）：\n")
        print("\n转换结果：")
        print(replace_ref_with_cite(text))
    except KeyboardInterrupt:
        print("\n输入被中断。")
