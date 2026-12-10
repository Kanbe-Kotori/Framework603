import numpy as np
from PIL import Image


STEP = 199
INPUT_PATH = "../_3_processing/CWT_CWRU/9/40.png"
OUTPUT_PATH = f"render/diffusion_{STEP}.png"
MODE = "gray"
SEED = 42

T = 1000
BETA_START = 1e-4
BETA_END = 0.02


def get_alpha_bars():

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


if __name__ == "__main__":

    # 检查 step
    if STEP < 0 or STEP > T:
        raise ValueError(
            f"STEP 必须在 0 ~ {T} 之间"
        )

    rng = np.random.default_rng(SEED)
    alpha_bars = get_alpha_bars()
    x0 = load_image(INPUT_PATH, MODE)
    xt = forward_diffusion(x0, STEP, alpha_bars, rng)
    save_image(xt, OUTPUT_PATH, MODE)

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