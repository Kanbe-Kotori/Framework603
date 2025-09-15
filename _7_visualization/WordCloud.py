from wordcloud import WordCloud
import matplotlib.pyplot as plt

text_path = "E:\\Resource\\写论文\\LLM综述\\title.txt"

with open(text_path, "r", encoding="utf-8") as f:
    text = f.read()

wc = WordCloud(
    width=800,
    height=400,
    background_color="white"
).generate(text)

plt.imshow(wc, interpolation="bilinear")
plt.axis("off")
plt.show()

wc.to_file("wordcloud.png")
