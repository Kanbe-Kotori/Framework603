import numpy as np
import matplotlib.pyplot as plt


if __name__ == '__main__':
    beta1 = 1e-4
    betaT = 0.02
    T = 1000

    betas = np.linspace(beta1, betaT, T)
    alphas = 1 - betas
    alphas_cumprod = np.cumprod(alphas)

    plt.figure(figsize=(8, 6))
    plt.plot(range(1, T + 1), alphas_cumprod, label="Cumulative Product of Alphas")
    plt.xlabel("Diffusion Steps")
    plt.ylabel("Alpha Cumulative Product")
    plt.title("Noise Weight (Alpha Cumulative Product) Across Diffusion Steps")
    plt.legend()
    plt.grid(True)
    plt.show()
