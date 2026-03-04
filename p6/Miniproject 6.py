import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.tri as mtri
from pathlib import Path

# ==== CONFIG ====
FILE  = "/Users/wangyuhan/Desktop/Mini Project 6.xlsx"
SHEET = "Graphing"          # change if you moved data
COL_NVDA = "NVDA(stock)"                 # exact header text
COL_MSFT = "MSFT(stock)"                 # exact header text
COL_PAY  = "B-Call"                      # exact header text
# ===============

def to_num(series):
    s = pd.Series(series, dtype="string").str.replace(",", "", regex=False).str.strip()
    return pd.to_numeric(s, errors="coerce")

def main():
    df = pd.read_excel(Path(FILE), sheet_name=SHEET)

    # Validate columns; if they don't exist, print available names and exit
    required = [COL_NVDA, COL_MSFT, COL_PAY]
    missing = [c for c in required if c not in df.columns]
    if missing:
        print("\n[ERROR] Missing columns:", missing)
        print("[INFO] Available columns:", list(df.columns))
        return

    # Coerce to numeric (handles '1,214,730' style)
    df[COL_NVDA] = to_num(df[COL_NVDA])
    df[COL_MSFT] = to_num(df[COL_MSFT])
    df[COL_PAY]  = to_num(df[COL_PAY])

    print("NaNs before drop:\n", df[[COL_NVDA, COL_MSFT, COL_PAY]].isna().sum())
    df = df.dropna(subset=[COL_NVDA, COL_MSFT, COL_PAY])
    print("Rows kept:", len(df))
    if len(df) < 10:
        print("[WARN] Very few aligned rows; surface may look jagged.")

    x = df[COL_NVDA].to_numpy()
    y = df[COL_MSFT].to_numpy()
    z = df[COL_PAY].to_numpy()

    triang = mtri.Triangulation(x, y)

    fig = plt.figure(figsize=(12, 10))
    ax = fig.add_subplot(111, projection="3d")
    surf = ax.plot_trisurf(triang, z, cmap="viridis", linewidth=0.1, antialiased=True, alpha=0.95)
    ax.tricontour(triang, z, levels=20, zdir="z", offset=0, cmap="viridis", linewidths=0.8)
    ax.set_title("3D Terminal Payoff Surface of Basket Call Option", fontsize=16)
    ax.set_xlabel("NVDA Price", fontsize=12)
    ax.set_ylabel("MSFT Price", fontsize=12)
    ax.set_zlabel("Terminal Payoff (USD)", fontsize=12)
    ax.set_zlim(0, float(np.nanmax(z)))
    fig.colorbar(surf, shrink=0.6, aspect=18, pad=0.1).set_label("Payoff Value (USD)")
    ax.view_init(elev=22, azim=-120)
    plt.tight_layout()
    plt.savefig("payoff_surface_3d_with_map.png", dpi=300, bbox_inches="tight")
    plt.show()

if __name__ == "__main__":
    main()
