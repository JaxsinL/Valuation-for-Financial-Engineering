import numpy as np
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D


NVDA0 = 176
MSFT0 = 476

w_nvda = 5_000_000 / NVDA0     
w_msft = 5_000_000 / MSFT0     

strike = 10_000_000


nvda_range = np.linspace(100, 300, 100)
msft_range = np.linspace(300, 600, 100)

NVDA, MSFT = np.meshgrid(nvda_range, msft_range)

basket_T = w_nvda * NVDA + w_msft * MSFT

payoff = np.maximum(basket_T - strike, 0)

fig = plt.figure(figsize=(12, 8))
ax = fig.add_subplot(111, projection='3d')

surf = ax.plot_surface(NVDA, MSFT, payoff, cmap='viridis', linewidth=0, antialiased=True)

ax.set_title("3D Surface: Basket Call Option Payoff", fontsize=16)
ax.set_xlabel("NVDA Price at Maturity", fontsize=12)
ax.set_ylabel("MSFT Price at Maturity", fontsize=12)
ax.set_zlabel("Payoff", fontsize=12)

fig.colorbar(surf, shrink=0.5, aspect=5)
plt.show()
