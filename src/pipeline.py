import numpy as np
from src.data.generate import generate_bonds, bond_price, ShiftConfig
from src.data.split import split_data
from src.models.baseline import RatingMeanBaseline
from src.models.quantile import QuantileSpreadModel
from src.calibration.cqr import CQR


def spread_to_price(df, spread_bps):
    y = df["curve_yield"].to_numpy() + np.asarray(spread_bps) / 1e4
    return bond_price(y, df["coupon"].to_numpy(), df["tenor"].to_numpy())


def _evaluate(df, lo, mid, hi):
    y, p = df["spread_bps"].to_numpy(), df["price"].to_numpy()
    # Price falls as yield rises, so the UPPER spread bound gives the LOWER price.
    p_lo, p_hi = spread_to_price(df, hi), spread_to_price(df, lo)
    return {
        "coverage": float(np.mean((y >= lo) & (y <= hi))),
        "price_coverage": float(np.mean((p >= p_lo) & (p <= p_hi))),
        "mean_width_bps": float(np.mean(hi - lo)),
        "mae_bps": float(np.mean(np.abs(y - mid))),
    }


def run_pipeline(n=20000, seed=42, miscoverage=0.1):
    df = generate_bonds(n, seed)
    train, cal, test = split_data(df, seed)

    baseline = RatingMeanBaseline().fit(train)
    model = QuantileSpreadModel(miscoverage, seed).fit(train)

    lo_c, _, hi_c = model.predict(cal)
    cqr = CQR(miscoverage).fit(lo_c, hi_c, cal["spread_bps"].to_numpy())

    def interval(d):
        lo, mid, hi = model.predict(d)
        lo, hi = cqr.predict(lo, hi)
        lo = np.maximum(lo, 0.0)          # true spreads are >= 5 bps, so safe
        return lo, np.clip(mid, lo, hi), hi

    res = {}
    t = _evaluate(test, *interval(test))
    res["test_coverage"] = t["coverage"]
    res["test_price_coverage"] = t["price_coverage"]
    res["test_mean_width_bps"] = t["mean_width_bps"]
    res["test_mae_bps"] = t["mae_bps"]
    res["baseline_mae_bps"] = float(np.mean(np.abs(test["spread_bps"].to_numpy() - baseline.predict(test))))

    lo_r, _, hi_r = model.predict(test)
    y_t = test["spread_bps"].to_numpy()
    res["raw_coverage_uncalibrated"] = float(np.mean((y_t >= lo_r) & (y_t <= hi_r)))
    res["conformal_q_bps"] = float(cqr.q_)

    oos = generate_bonds(5000, seed + 1)                                   # fresh seed
    res["oos_coverage"] = _evaluate(oos, *interval(oos))["coverage"]

    shifted = generate_bonds(5000, seed + 1000, ShiftConfig(spread_mult=1.5, noise_mult=1.5))
    s = _evaluate(shifted, *interval(shifted))
    res["shift_coverage"] = s["coverage"]
    res["shift_mean_width_bps"] = s["mean_width_bps"]
    return res