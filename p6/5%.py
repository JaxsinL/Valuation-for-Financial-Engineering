import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path

def plot_pnl_distribution(
    file_path: str,
    sheet_name: str = "Exotic Option Pricing",
    residual_col: int = 22,
    start_row: int = 8
):
    file_path = Path(file_path)

    df_pricing = pd.read_excel(
        file_path,
        sheet_name=sheet_name,
        header=None,
        engine="openpyxl"
    )

    pnl_data = df_pricing.iloc[start_row:, residual_col]
    pnl_data = pd.to_numeric(pnl_data, errors="coerce").dropna()

    pnl_5th_percentile = np.percentile(pnl_data, 5)
    unhedgeable_risk_premium = 0.25 * abs(pnl_5th_percentile)

    plt.figure(figsize=(10, 6))
    plt.hist(pnl_data, bins=50, edgecolor="black", density=True, alpha=0.7)

    plt.axvline(0, color="red", linestyle="--", label="Zero P&L (Perfect Hedge)")
    plt.axvline(
        pnl_5th_percentile,
        color="darkorange",
        linestyle="-",
        linewidth=2,
        label=f"5th Percentile Loss: ${pnl_5th_percentile:,.0f}"
    )

    plt.title("Distribution of Static Replication P&L (Unhedgeable Risk)", fontsize=14)
    plt.xlabel("P&L of Hedged Portfolio at Maturity (USD)", fontsize=12)
    plt.ylabel("Density", fontsize=12)

    plt.text(
        0.95,
        0.95,
        (
            f"Premium Base (5% Loss): ${abs(pnl_5th_percentile):,.0f}\n"
            f"Premium (25%): ${unhedgeable_risk_premium:,.0f}"
        ),
        transform=plt.gca().transAxes,
        ha="right",
        va="top",
        bbox=dict(boxstyle="round,pad=0.5", fc="white", alpha=0.6),
    )

    plt.legend()
    plt.grid(axis="y", alpha=0.5)
    plt.tight_layout()

    output_name = "pnl_distribution_graph.png"
    plt.savefig(output_name, dpi=300)
    plt.show()

    print(f"Saved P&L distribution graph to: {output_name}")
    print(f"5th percentile P&L (base for premium): ${pnl_5th_percentile:,.0f}")
    print(f"Unhedgeable Risk Premium (25% of base): ${unhedgeable_risk_premium:,.0f}")


if __name__ == "__main__":
    excel_path = "/Users/wangyuhan/Desktop/Mini Project 6.xlsx"
    plot_pnl_distribution(excel_path)
