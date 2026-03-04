
import pandas as pd
import numpy as np
from dateutil.relativedelta import relativedelta
import argparse
import matplotlib.pyplot as plt

def coupon_schedule(maturity, issue_date, freq=2):
    step = relativedelta(months=int(12/freq))
    dates = []
    d = pd.Timestamp(maturity)
    for _ in range(240):
        dates.append(d)
        d = d - step
        if d < pd.Timestamp(issue_date) - step:
            break
    return sorted(dates)

def accrual_fraction(last_coupon, next_coupon, valuation_date):
    return (pd.Timestamp(valuation_date) - last_coupon).days / (next_coupon - last_coupon).days

def yearfrac(start, end, denom=365.25):
    return (pd.Timestamp(end) - pd.Timestamp(start)).days / denom

def fit_zero_curve_from_csv(
        bonds_csv: str,
        valuation_date: str = "2025-02-28",
        frequency: int = 2,
        notional: float = 100.0,
        daycount_denom: float = 365.25,
        use_ask_price: bool = True
    ):
    df = pd.read_csv(bonds_csv)
    val = pd.Timestamp(valuation_date)
    price_col = "Ask Price" if use_ask_price else "Bid Price"
    # Build records
    records = []
    for _, row in df.iterrows():
        issue = pd.to_datetime(row["Issue Date"])
        maturity = pd.to_datetime(row["Maturity"])
        cpn_percent = float(row["Cpn"])
        clean = float(row[price_col])
        sched = coupon_schedule(maturity, issue, freq=frequency)
        past = [d for d in sched if d <= val]
        future = [d for d in sched if d > val]
        if not future:
            continue
        last_coupon = past[-1] if past else future[0] - relativedelta(months=int(12/frequency))
        next_coupon = future[0]
        coupon_per_period = cpn_percent / frequency
        ai = coupon_per_period * max(0.0, accrual_fraction(last_coupon, next_coupon, val))
        dirty = clean + ai
        cfs = []
        for d in future:
            cf = coupon_per_period
            if d == maturity:
                cf += notional
            cfs.append((d, cf))
        records.append((dirty, cfs))
    # Collect date columns
    all_dates = sorted({d for _, cfs in records for d,_ in cfs})
    jmap = {d:i for i,d in enumerate(all_dates)}
    A = np.zeros((len(records), len(all_dates)))
    b = np.zeros(len(records))
    for i, (dirty, cfs) in enumerate(records):
        b[i] = dirty
        for d, cf in cfs:
            A[i, jmap[d]] += cf
    # Solve constrained least squares if SciPy is available
    try:
        import scipy.optimize as opt
        res = opt.lsq_linear(A, b, bounds=(0.0, 1.0))
        P = res.x
    except Exception:
        P, *_ = np.linalg.lstsq(A, b, rcond=None)
        P = np.clip(P, 0.0, 1.0)
    # Monotone adjustment (pool-adjacent-violators)
    P_adj = P.copy()
    for i in range(1, len(P_adj)):
        if P_adj[i] > P_adj[i-1]:
            j = i
            while j>0 and P_adj[j] > P_adj[j-1]:
                avg = 0.5*(P_adj[j] + P_adj[j-1])
                P_adj[j] = P_adj[j-1] = avg
                j -= 1
    # Build curve
    rows = []
    for d, p in zip(all_dates, P_adj):
        t = yearfrac(val, d, denom=daycount_denom)
        if t <= 0:
            continue
        p = float(np.clip(p, 1e-12, 1.0))
        r = -np.log(p)/t
        rows.append({"Date": d.date(), "Years": t, "DiscountFactor": p, "r_cc": r})
    curve = pd.DataFrame(rows).sort_values("Years").reset_index(drop=True)
    return curve

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bonds_csv", default="bonds_from_excel.csv")
    ap.add_argument("--valuation_date", default="2025-02-28")
    ap.add_argument("--use_ask", action="store_true")
    args = ap.parse_args()

    curve = fit_zero_curve_from_csv(
        bonds_csv=args.bonds_csv,
        valuation_date=args.valuation_date,
        use_ask_price=args.use_ask
    )

    # Save outputs
    curve.to_csv("zero_curve_from_csv.csv", index=False)

    # Key tenors
    tenors = np.array([0.5,1,2,3,5,7,10,20,30], dtype=float)
    # Interp on ln P for consistency
    T = curve["Years"].to_numpy()
    lnP = -curve["r_cc"].to_numpy()*T
    lnP_interp = np.interp(tenors, T, lnP, left=lnP[0], right=lnP[-1])
    r_key = -lnP_interp/tenors
    key = pd.DataFrame({"Years": tenors, "r_cc": r_key, "ZeroRate_% (cc)": 100*r_key})
    key.to_csv("zero_curve_key_tenors_from_csv.csv", index=False)

    # Plot
    import matplotlib.pyplot as plt
    plt.figure(figsize=(8,5))
    plt.plot(curve["Years"], curve["r_cc"])
    plt.xlabel("Maturity (years)")
    plt.ylabel("Zero rate, continuously compounded")
    plt.title("Zero Curve from CSV (continuously compounded)")
    plt.tight_layout()
    plt.savefig("zero_curve_from_csv.png")

    # Console preview
    print(key)

if __name__ == "__main__":
    main()
