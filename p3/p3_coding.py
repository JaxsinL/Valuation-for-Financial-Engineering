import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


PATH_PROJECT = "/Download/Fall_2025/6103/project_3.xlsx"  
OUT_XLSX     = "/Download/Fall_2025/6103/Task6_NewMetric_User2500.xlsx"
IMG_DIR      = "/Download/Fall_2025/6103/task6_imgs_task6"

A_MULTS = np.array([0.6, 0.8, 1.0, 1.2, 1.4, 1.6])
B_MULTS = np.array([0.6, 0.8, 1.0, 1.2, 1.6])
# ------------------------------

os.makedirs(IMG_DIR, exist_ok=True)

raw = pd.read_excel(PATH_PROJECT, sheet_name="Bond Cashflow")

cases = raw[~raw['PV of A tranche'].isna()].copy()
scen  = cases[cases['B default (0/1)'].isin([0, 1])].reset_index(drop=True)

A_pv = scen['PV of A tranche'].astype(float).values
B_pv = scen['PV of B tranche'].astype(float).values
R_pv = scen['PV of residual'].astype(float).values
T_pv = A_pv + B_pv + R_pv

A_def = scen['A default (0/1)'].astype(int).values
B_def = scen['B default (0/1)'].astype(int).values

A_pv_max = float(np.max(A_pv))
B_pv_max = float(np.max(B_pv))
eps = 1e-4
A_coupon_shortfall = (A_pv < A_pv_max - eps).astype(int)
B_coupon_shortfall = (B_pv < B_pv_max - eps).astype(int)

EA, EB, ER, ET = A_pv.mean(), B_pv.mean(), R_pv.mean(), T_pv.mean()
X = np.vstack([A_pv - EA, B_pv - EB, R_pv - ER, T_pv - ET]).T  # shape (2500, 4)
N = X.shape[0]
Cov = (X.T @ X) / N
Cov_df = pd.DataFrame(Cov, index=['A','B','R','T'], columns=['A','B','R','T'])

# - A "price" is the header cell with A face/Aa-price number (raw.iloc[0,1])
Price_A = float(raw.iloc[0, 1])

cand_B = [v for v in raw.select_dtypes(include=[np.number]).values.flatten() if 1.10e7 < v < 1.13e7]
Price_B = float(pd.Series(cand_B).median()) if len(cand_B) > 0 else 11_000_000.0

cov_AT = Cov_df.loc['A', 'T']
cov_BT = Cov_df.loc['B', 'T']

k_A = (EA - Price_A) / cov_AT if cov_AT != 0 else np.nan
k_B = (EB - Price_B) / cov_BT if cov_BT != 0 else np.nan
k_vals = [v for v in [k_A, k_B] if pd.notna(v) and np.isfinite(v)]
k = float(np.mean(k_vals)) if k_vals else 0.0

Val_A_base = EA - k * cov_AT
Val_B_base = EB - k * cov_BT
Val_R_base = ER - k * Cov_df.loc['R', 'T']

# 5)  — show how changing A and B debt levels affects value/return & default likelihood
#    Use identity T = A + B + R to re-tranche each path with multipliers (no re-simulation).
A_face_base = float(raw.iloc[0, 1]) if pd.notna(raw.iloc[0, 1]) else 20_000_000.0  # used as face anchor
B_face_base = 10_000_000.0

# Calibrate PD thresholds to preserve your empirical base PDs
PD_A_base = float(A_def.mean())
PD_B_base = float(B_def.mean())
margin_A_base = T_pv - A_pv
margin_B_base = T_pv - A_pv - B_pv
tau_A = float(np.quantile(margin_A_base, PD_A_base))
tau_B = float(np.quantile(margin_B_base, PD_B_base))

sweep_records = []
for bm in B_MULTS:
    for am in A_MULTS:
        A_scaled = am * A_pv
        B_scaled = bm * B_pv
        R_scaled = T_pv - A_scaled - B_scaled

        EA_s, EB_s, ER_s = A_scaled.mean(), B_scaled.mean(), R_scaled.mean()
        covA_s = ((A_scaled - A_scaled.mean()) * (T_pv - ET)).mean()
        covB_s = ((B_scaled - B_scaled.mean()) * (T_pv - ET)).mean()
        covR_s = ((R_scaled - R_scaled.mean()) * (T_pv - ET)).mean()

        ValA = EA_s - k * covA_s
        ValB = EB_s - k * covB_s
        ValR = ER_s - k * covR_s

        ER_A_proxy = ValA / (am * A_face_base)
        ER_B_proxy = ValB / (bm * B_face_base)

        PD_A = float((T_pv - A_scaled < tau_A).mean())
        PD_B = float((T_pv - A_scaled - B_scaled < tau_B).mean())

        A_short = float((A_scaled < am * A_pv_max - eps).mean())
        B_short = float((B_scaled < bm * B_pv_max - eps).mean())

        sweep_records.append(dict(
            A_mult=am, B_mult=bm,
            Value_A=ValA, Value_B=ValB, Value_R=ValR,
            ER_A_proxy=ER_A_proxy, ER_B_proxy=ER_B_proxy,
            PD_A=PD_A, PD_B=PD_B,
            Freq_A_coupon_shortfall=A_short,
            Freq_B_coupon_shortfall=B_short,
        ))

sweep = pd.DataFrame(sweep_records).sort_values(['B_mult','A_mult']).reset_index(drop=True)

plt.figure(figsize=(8,5))
for bm in B_MULTS:
    sub = sweep[sweep.B_mult == bm]
    plt.plot(sub['A_mult'], sub['ER_A_proxy'], marker='o', label=f'B x{bm:.1f}')
plt.xlabel('A debt level (× base)')
plt.ylabel('Expected return proxy (A) = Value/Face')
plt.title('Class A: Expected return vs A size (lines by B size)')
plt.legend(); plt.tight_layout()
plt.savefig(os.path.join(IMG_DIR, "ER_A_proxy.png")); plt.close()

plt.figure(figsize=(8,5))
for bm in B_MULTS:
    sub = sweep[sweep.B_mult == bm]
    plt.plot(sub['A_mult'], sub['ER_B_proxy'], marker='o', label=f'B x{bm:.1f}')
plt.xlabel('A debt level (× base)')
plt.ylabel('Expected return proxy (B) = Value/Face')
plt.title('Class B: Expected return vs A size (lines by B size)')
plt.legend(); plt.tight_layout()
plt.savefig(os.path.join(IMG_DIR, "ER_B_proxy.png")); plt.close()

plt.figure(figsize=(8,5))
for bm in B_MULTS:
    sub = sweep[sweep.B_mult == bm]
    plt.plot(sub['A_mult'], sub['PD_A'], marker='o', label=f'B x{bm:.1f}')
plt.xlabel('A debt level (× base)')
plt.ylabel('Default likelihood of Class A')
plt.title('Class A: Default probability vs A size (lines by B size)')
plt.legend(); plt.tight_layout()
plt.savefig(os.path.join(IMG_DIR, "PD_A.png")); plt.close()

plt.figure(figsize=(8,5))
for bm in B_MULTS:
    sub = sweep[sweep.B_mult == bm]
    plt.plot(sub['A_mult'], sub['PD_B'], marker='o', label=f'B x{bm:.1f}')
plt.xlabel('A debt level (× base)')
plt.ylabel('Default likelihood of Class B')
plt.title('Class B: Default probability vs A size (lines by B size)')
plt.legend(); plt.tight_layout()
plt.savefig(os.path.join(IMG_DIR, "PD_B.png")); plt.close()

per_case = pd.DataFrame({
    'CaseID': np.arange(1, len(scen)+1),
    'PV_A_rf': A_pv, 'PV_B_rf': B_pv, 'PV_R_rf': R_pv, 'PV_T_rf': T_pv,
    'A_default_01': A_def, 'B_default_01': B_def,
    'A_coupon_shortfall_01': A_coupon_shortfall, 'B_coupon_shortfall_01': B_coupon_shortfall
})

with pd.ExcelWriter(OUT_XLSX, engine="xlsxwriter") as writer:
    inputs = pd.DataFrame({
        'Parameter': [
            'A_face_base (price cell)',
            'B_face_base',
            'E[PV_A_rf]', 'E[PV_B_rf]', 'E[PV_R_rf]', 'E[PV_T_rf]',
            'Price_A (sheet)', 'Price_B (sheet)', 'k (shared cost of risk)',
            'PD_A_base', 'PD_B_base', 'A_pv_max', 'B_pv_max',
            'tau_A (threshold)', 'tau_B (threshold)', 'N_cases'
        ],
        'Value': [
            float(raw.iloc[0,1]) if pd.notna(raw.iloc[0,1]) else np.nan,
            10_000_000.0,
            EA, EB, ER, ET,
            Price_A, Price_B, k,
            PD_A_base, PD_B_base, A_pv_max, B_pv_max,
            tau_A, tau_B, int(N)
        ]
    })
    inputs.to_excel(writer, sheet_name="Inputs", index=False)

    Cov_df.to_excel(writer, sheet_name="Covariance")

    per_case.to_excel(writer, sheet_name="PerCase_2500", index=False)

    sweep.to_excel(writer, sheet_name="Sweep_AB", index=False)

    ws = writer.book.add_worksheet("Charts")
    ws.insert_image("B2",  os.path.join(IMG_DIR, "ER_A_proxy.png"))
    ws.insert_image("B23", os.path.join(IMG_DIR, "ER_B_proxy.png"))
    ws.insert_image("N2",  os.path.join(IMG_DIR, "PD_A.png"))
    ws.insert_image("N23", os.path.join(IMG_DIR, "PD_B.png"))

print(f"Saved: {OUT_XLSX}")
