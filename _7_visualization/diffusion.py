import numpy as np
from PIL import Image


# ============================================================
# 在这里直接设置参数
# ============================================================

INPUT_PATH = "input.jpg"          # 输入图片
OUTPUT_PATH = "render/diffusion.png"        # 输出图片

STEP = 500                        # 扩散步数：0 ~ 1000

MODE = "gray"                     # "gray" = 黑白
                                  # "rgb"  = 彩色

SEED = 42                         # 随机种子
                                  # 设置为 None 则每次噪声不同


# ============================================================
# 经典 DDPM 参数
# ============================================================

T = 1000

BETA_START = 1e-4
BETA_END = 0.02


def get_alpha_bars():
    """
    经典 DDPM linear beta schedule

    beta_1 = 0.0001
    beta_T = 0.02
    T = 1000
    """

    betas = np.linspace(
        BETA_START,
        BETA_END,
        T,
        dtype=np.float64
    )

    alphas = 1.0 - betas

    alpha_bars = np.cumprod(alphas)

    return alpha_bars


def load_image(path, mode):
    """
    加载图片，并转换到 [-1, 1]
    """

    img = Image.open(path)

    if mode == "gray":
        img = img.convert("L")

    elif mode == "rgb":
        img = img.convert("RGB")

    else:
        raise ValueError(
            'MODE 必须是 "gray" 或 "rgb"'
        )

    x = np.array(img, dtype=np.float32)

    # [0,255] -> [0,1]
    x = x / 255.0

    # [0,1] -> [-1,1]
    x = x * 2.0 - 1.0

    return x


def forward_diffusion(x0, step, alpha_bars, rng):
    """
    DDPM 前向扩散：

    x_t =
        sqrt(alpha_bar_t) * x_0
        +
        sqrt(1 - alpha_bar_t) * epsilon

    epsilon ~ N(0, I)
    """

    if step == 0:
        return x0.copy()

    alpha_bar_t = alpha_bars[step - 1]

    noise = rng.standard_normal(
        x0.shape
    ).astype(np.float32)

    xt = (
        np.sqrt(alpha_bar_t) * x0
        +
        np.sqrt(1.0 - alpha_bar_t) * noise
    )

    return xt


def save_image(x, path, mode):
    """
    将 diffusion 结果保存成普通图片
    """

    # [-1,1] -> [0,1]
    x = (x + 1.0) / 2.0

    # 高斯噪声可能使数值超出范围
    x = np.clip(x, 0.0, 1.0)

    # [0,1] -> [0,255]
    x = (x * 255).round().astype(np.uint8)

    if mode == "gray":
        img = Image.fromarray(x, mode="L")

    else:
        img = Image.fromarray(x, mode="RGB")

    img.save(path)


# ============================================================
# 主程序
# ============================================================

if __name__ == "__main__":

    # 检查 step
    if STEP < 0 or STEP > T:
        raise ValueError(
            f"STEP 必须在 0 ~ {T} 之间"
        )

    # 随机数生成器
    rng = np.random.default_rng(SEED)

    # 获取经典 DDPM schedule
    alpha_bars = get_alpha_bars()

    # 读取原图
    x0 = load_image(
        INPUT_PATH,
        MODE
    )

    # diffusion 加噪
    xt = forward_diffusion(
        x0,
        STEP,
        alpha_bars,
        rng
    )

    # 保存结果
    save_image(
        xt,
        OUTPUT_PATH,
        MODE
    )

    # 输出当前参数
    if STEP == 0:
        alpha_bar = 1.0
    else:
        alpha_bar = alpha_bars[STEP - 1]

    print("========== DDPM Forward Diffusion ==========")

    print(f"Input       : {INPUT_PATH}")
    print(f"Output      : {OUTPUT_PATH}")
    print(f"Mode        : {MODE}")
    print(f"Step        : {STEP} / {T}")

    print(
        f"alpha_bar   : {alpha_bar:.8f}"
    )

    print(
        f"Signal      : {np.sqrt(alpha_bar):.8f}"
    )

    print(
        f"Noise       : {np.sqrt(1-alpha_bar):.8f}"
    )

    print("Done.")