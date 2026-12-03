"""Lewis & Clark scenarios after the fall 2026 entering class (December 2026).

Rerun of the November generic scenarios with L&C's actual entering classes and the
college's own planning figures (CAS faculty-meeting materials, Sept to Dec 2026).

Enrollment
  Undergraduates in fall y = UG_RATIO x (entering classes y-3 .. y), from fall 2026 on.
  UG_RATIO = 0.923, the fall 2025 ratio: 2,011 undergraduates over the 2022-2025 classes.
  Fall 2024 uses the Finance Division's 2,120; fall 2025 uses 2,011.
  Law and graduate enrollment is held at its fall 2023 IPEDS level (1,332).
  Entering classes from fall 2027: 450 ("plan", the FY28 budget model) or 375 ("downside",
  the level the college says it must be ready for). BAC check: 450 sustained gives about
  1,670 CAS students; the plan path here gives 1,662 undergraduates by fall 2031.

Costs
  scale  revenue and expenses move with enrollment (paper's assumption)
  half   half of expenses are fixed (the college covers $12.5M of the $16M FY28 CAS gap
         with reserves, offsets and deferred maintenance and cuts $3.5M, so costs lag)

Sector
  flat       every other college stays at its 2023 level
  declining  every other college follows the paper's gradual 15% decline by 2029,
             with the same cost case as L&C

Stated-reserves stress case (new, December 3, 2026)
  The model's liquidity input is a proxy: unrestricted net assets over daily cash
  expenses (IPEDS has no cash line). For L&C in FY2023 that is $145.2M, about 425 days,
  and it includes plant and board-designated funds. The college states its cash reserves
  at about $50M (BAC, Nov 2026) to $50-60M (Dean, Nov 3 minutes). The stress case rescales
  L&C's unrestricted net assets in every year so FY2026 equals the stated reserves, then
  draws them down by the planned CAS cash draws ($6.0M FY2027, $6.33M FY2028, and $6.33M a
  year after that) in place of the model's own drawdown. Other colleges keep the proxy, so
  this is an upper-bound stress test for L&C, not a like-for-like comparison.

Scores for year t use data from year t-2 and cover closure in t to t+2 (model F).
Writes output/lc_scenarios_2026.csv and output/lc_scenarios_2026_summary.csv.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from features import FEATURES, LAST_DATA_YEAR, add_features, entity_panel, load_cpi, model_data
from modeling import fit
from scenarios import FLOW_EXP, FLOW_REV, HORIZON, SCALE

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "output"
PROC = ROOT / "data" / "processed"

UG_RATIO = 0.923
GRAD_LAW_2023 = 1332
UG_OVERRIDE = {2024: 2120, 2025: 2011}
PATHS = {"flat": None, "plan450": 450, "downside375": 375}

# planned CAS cash draws by fiscal year, nominal $M (BAC Oct and Nov 2026)
DRAWS = {2027: 6.0, 2028: 6.33, 2029: 6.33, 2030: 6.33, 2031: 6.33}
RESERVES = {"low": 50.0, "mid": 55.0, "high": 60.0}  # end of FY2026, nominal $M
CPI_2025 = 322.0          # config/cpi.csv, 2025 annual average
CPI_2023 = 304.702        # the model's dollar base
CPI_GROWTH = 0.027        # assumed after 2025


def to_2023_dollars(x_musd: float, fy: int) -> float:
    cpi = CPI_2025 * (1 + CPI_GROWTH) ** max(fy - 2025, 0)
    return x_musd * 1e6 * CPI_2023 / cpi


def lc_multipliers(path: str, total_2023: float) -> dict[int, float]:
    cls = pd.read_csv(ROOT / "config" / "lc_entering_classes_2026.csv").set_index("fall").entering_class
    cls = cls.to_dict()
    for y in range(2027, HORIZON + 1):
        cls[y] = PATHS[path] if PATHS[path] else None
    out = {}
    for y in range(LAST_DATA_YEAR + 1, HORIZON + 1):
        if PATHS[path] is None:
            out[y] = 1.0
            continue
        ug = UG_OVERRIDE.get(y) or UG_RATIO * sum(cls[k] for k in range(y - 3, y + 1))
        out[y] = (ug + GRAD_LAW_2023) / total_2023
    return out


def project(base, lc, lc_mult, lc_fixed, sector, sector_fixed, reserve=None):
    last = base[base.year == LAST_DATA_YEAR].set_index("opeid6")
    years = list(range(LAST_DATA_YEAR + 1, HORIZON + 1))
    hist = base.copy()
    k = None
    if reserve is not None:
        k = to_2023_dollars(reserve, 2026) / last.loc[lc, "net_assets_unres"]
        hist.loc[hist.opeid6 == lc, "net_assets_unres"] *= k
        last = hist[hist.year == LAST_DATA_YEAR].set_index("opeid6")
    unres = last["net_assets_unres"].copy()
    base_result = last[FLOW_REV] - last[FLOW_EXP]
    rows = []
    for y in years:
        step = min(max(y - 2024, 0), 5)
        m = pd.Series(1 - 0.03 * step if sector == "declining" else 1.0, index=last.index)
        fixed = pd.Series(sector_fixed, index=last.index)
        m.loc[lc], fixed.loc[lc] = lc_mult[y], lc_fixed
        r = last.copy()
        r["year"] = y
        for c in SCALE:
            f = (fixed + (1 - fixed) * m) if c.startswith("exp_") else m
            r[c] = last[c] * f
        result = r[FLOW_REV] - r[FLOW_EXP]
        unres = unres + (result - base_result).fillna(0)
        if reserve is not None:  # stated reserves drawn as planned, replacing the model's drawdown
            drawn = sum(to_2023_dollars(v, fy) for fy, v in DRAWS.items() if fy <= y)
            unres.loc[lc] = last.loc[lc, "net_assets_unres"] - drawn
        r["net_assets_unres"] = unres
        rows.append(r.reset_index())
    return pd.concat([hist, pd.concat(rows, ignore_index=True)], ignore_index=True), k


def main() -> None:
    base, _ = entity_panel()
    active = set(base.loc[base.year == LAST_DATA_YEAR, "opeid6"])
    md = pd.read_parquet(PROC / "model_data.parquet")
    lagged = [c for c in md.columns if "_L" in c and c.rsplit("_L", 1)[0] in FEATURES]
    lo, hi = md[lagged].min(), md[lagged].max()
    model = fit("F", md[md.t <= LAST_DATA_YEAR - 2], "closed_3yr")
    cpi = load_cpi()
    for y in range(LAST_DATA_YEAR + 1, HORIZON + 1):
        cpi.loc[y] = 1.0

    peers = pd.read_csv(ROOT / "config" / "peers.csv")
    unit2ope = base.drop_duplicates("UNITID").set_index("UNITID")["opeid6"]
    peers["opeid6"] = peers.unitid.map(unit2ope)
    lc = peers.loc[peers.key == "lewis-clark", "opeid6"].iloc[0]
    total_2023 = base.loc[(base.opeid6 == lc) & (base.year == LAST_DATA_YEAR), "enr_total"].iloc[0]

    runs = []
    for path in PATHS:
        for costs, fixed in [("scale", 0.0), ("half", 0.5)]:
            if path == "flat" and costs == "half":
                continue
            for sector in ["flat", "declining"]:
                runs.append(dict(path=path, costs=costs, fixed=fixed, sector=sector, reserve="proxy"))
    for path in ["plan450", "downside375"]:
        for sector in ["flat", "declining"]:
            for rk in RESERVES:
                runs.append(dict(path=path, costs="half", fixed=0.5, sector=sector, reserve=rk))

    rows = []
    for run in runs:
        mult = lc_multipliers(run["path"], total_2023)
        res = None if run["reserve"] == "proxy" else RESERVES[run["reserve"]]
        panel, k = project(base, lc, mult, run["fixed"], run["sector"], run["fixed"], res)
        e = add_features(panel, cpi=cpi)
        d = model_data(e, t_last=HORIZON + 2)
        d = d[(d.t >= LAST_DATA_YEAR + 3) & d.opeid6.isin(active)].copy()
        d[lagged] = d[lagged].clip(lo, hi, axis=1)
        d["p"] = np.clip(model.predict(d), 0, 1)
        np4 = d[(d.forprofit == 0) & (d.four_year == 1)]
        for t, g in d.groupby("t"):
            ref = np4[np4.t == t]["p"]
            p_lc = g.loc[g.opeid6 == lc, "p"].iloc[0]
            pg = g[g.opeid6.isin(set(peers.opeid6))]
            days = e.loc[(e.opeid6 == lc) & (e.year == t - 2), "days_cash"]
            rows.append({**{k_: v for k_, v in run.items() if k_ != "fixed"}, "t": t,
                         "lc_score": p_lc,
                         "lc_percentile": 100 * (ref < p_lc).mean(),
                         "lc_rank_of_peers": int((pg.p > p_lc).sum() + 1),
                         "n_peers": len(pg),
                         "np4_median": ref.median(),
                         "lc_undergrads_fall": round(mult.get(t - 2, 1.0) * total_2023 - GRAD_LAW_2023)
                         if run["path"] != "flat" else None,
                         "lc_days_cash_proxy": float(days.iloc[0]) if len(days) else None,
                         "reserve_scale": k})
        mine = {r["t"]: r["lc_score"] for r in rows[-d.t.nunique():]}
        print(run["path"], run["costs"], run["sector"], run["reserve"],
              f"t2028={mine.get(2028, np.nan):.4%}", f"t2031={mine.get(2031, np.nan):.4%}", flush=True)

    out = pd.DataFrame(rows)
    out.to_csv(OUT / "lc_scenarios_2026.csv", index=False)
    s = out[out.t.isin([2028, 2031])].pivot_table(
        index=["path", "costs", "reserve", "sector"], columns="t",
        values=["lc_score", "lc_percentile", "lc_rank_of_peers", "lc_days_cash_proxy"])
    s.columns = [f"{a}_{b}" for a, b in s.columns]
    s.reset_index().to_csv(OUT / "lc_scenarios_2026_summary.csv", index=False)
    print(s.round(4).to_string())


if __name__ == "__main__":
    main()
