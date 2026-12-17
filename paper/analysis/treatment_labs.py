"""Laboratory values and treatment orders: the eight pairs, their daily course and two treatment chains"""

import os
import glob
import pickle
from concurrent.futures import ProcessPoolExecutor
from datetime import timedelta
import numpy as np
import pandas as pd
from watcher.general_params import watcher_config as config
from .trajectory_counts import trajectory_counts
from .code_brier import availability
from ..paths import MC, MAX_WORKERS, out_dir

WALK_DIR = out_dir("treatment_labs/pairs")
PAIR_SUMMARY = out_dir("treatment_labs/summary")
DAILY_SUMMARY = out_dir("treatment_labs/daily_course")
CHAINS = os.path.join(out_dir("treatment_labs/chains"), "chains_with_intervals.csv")
NEUTROPHIL_DIR = out_dir("treatment_labs/neutrophil")
DAILY_COURSE = os.path.join(NEUTROPHIL_DIR, "daily_course.csv")
NEUTROPHIL_COHORT = os.path.join(NEUTROPHIL_DIR, "cohort.csv")
TIME_OF_EVAL_HOURS = 12
HORIZON_DAYS = 7
AT_RISK_HOURS = 48
START_WINDOWS = (6, 24, 48, 72, 168)
LOOKBACK_HOURS = 24
GAP_EDGES = (6, 12, 24, 48, 72, 120)
COURSE_WINDOWS = ((0, 24), (24, 48), (48, 72), (72, 96))
COURSE_LABELS = ["0-24", "24-48", "48-72", "72-96"]
START_WITHIN_HOURS = 24
START_GAP_HOURS = 48
H = np.timedelta64(1, "h")
D = np.timedelta64(1, "D")
T_DMG, T_DSC, T_PSC, T_INJ, T_LAB, T_EOT = 0, 2, 4, 5, 6, 7
EXCLUDED_TYPES = (T_DMG, T_EOT)
NUMBER = r"^\s*[<>=]*\s*(-?[0-9]*\.?[0-9]+)"
LABS = {
    "Hb": (["2A9900000019---53"], "g/dL"),
    "Plt": (["2A9900000019---55"], "×10^4/μL"),
    "K": (["3H0150000023---01"], "mmol/L"),
    "Mg": (["3H0250000023---01"], "mg/dL"),
    "P": (["3H0400000023---01"], "mg/dL"),
    "Glu": (["3H0800000019---85", "3D010*"], "mg/dL"),
    "CRP": (["5C0700000023---01"], "mg/dL"),
    "Cr": (["3C0150000023---01"], "mg/dL"),
    "INR": (["2B0300000022---57"], "no_unit"),
    "APTT": (["2B0200000022---51"], "sec"),
}
DRUGS = {
    "RBC": ["B05AX01"],
    "PLT": ["B05AX02"],
    "K_supp": ["A12BA", "B05XA01"],
    "K_lower": ["V03AE01", "V03AE09", "V03AE10"],
    "Mg_supp": ["B05XA05", "A12CC"],
    "P_supp": ["B05XA09"],
    "insulin": ["A10A"],
    "antibiotic": ["J01"],
    "warfarin": ["B01AA03"],
    "heparin": ["B01AB01"],
}
PAIRS = {
    "Hb<8_RBC": ("Hb", lambda x: x < 8, "RBC", (10, np.inf), "low"),
    "Plt<2_PLT": ("Plt", lambda x: x < 2, "PLT", (5, np.inf), "low"),
    "K<3.5_supp": ("K", lambda x: x < 3.5, "K_supp", (3.5, 5.0), "low"),
    "K>5.5_lower": ("K", lambda x: x > 5.5, "K_lower", (3.5, 5.0), "high"),
    "Mg<1.5_supp": ("Mg", lambda x: x < 1.5, "Mg_supp", (1.5, 2.5), "low"),
    "P<2.0_supp": ("P", lambda x: x < 2.0, "P_supp", (2.0, 4.5), "low"),
    "Glu>200_insulin": ("Glu", lambda x: x > 200, "insulin", (70, 200), "high"),
    "CRP>10_antibiotic": ("CRP", lambda x: x > 10, "antibiotic", (-np.inf, 1), "high"),
}
THRESHOLD = {
    "Hb<8_RBC": 8,
    "Plt<2_PLT": 2,
    "K<3.5_supp": 3.5,
    "K>5.5_lower": 5.5,
    "Mg<1.5_supp": 1.5,
    "P<2.0_supp": 2.0,
    "Glu>200_insulin": 200,
    "CRP>10_antibiotic": 10,
}
ORDER_TEST = {
    **{pair: (lab, 72 if lab == "CRP" else 24) for pair, (lab, *_) in PAIRS.items()},
    "warfarin_INR": ("INR", 72),
    "heparin_APTT": ("APTT", 24),
}
DRUG_OF_TEST = {
    **{p: PAIRS[p][2] for p in PAIRS},
    "warfarin_INR": "warfarin",
    "heparin_APTT": "heparin",
}
RETEST = {
    "Hb": lambda x: np.where(x < 8, "<8", ">=8"),
    "Plt": lambda x: np.where(x < 2, "<2", ">=2"),
    "K": lambda x: np.where(x < 3.5, "<3.5", np.where(x > 5.5, ">5.5", "3.5-5.5")),
    "Mg": lambda x: np.where(x < 1.5, "<1.5", ">=1.5"),
    "P": lambda x: np.where(x < 2.0, "<2.0", ">=2.0"),
    "Glu": lambda x: np.where(x > 200, ">200", "<=200"),
    "CRP": lambda x: np.where(x > 10, ">10", "<=10"),
    "Cr": lambda x: np.where(x > 1.2, ">1.2", "<=1.2"),
}
NEXT_DAY_PAIRS = [p for p in PAIRS if p != "CRP>10_antibiotic"]
CHAIN_LABS = {
    "Glu": (["3H0800000019---85", "3D010*"], "mg/dL"),
    "WBC": (["2A9900000019---52"], "×10^3/μL"),
    "Neut%": (["2A1600000019---51"], "%"),
}
CHAIN_DRUGS = {
    "insulin": ["A10A"],
    "chemo": ["L01A", "L01B", "L01C", "L01D", "L01XA"],
    "steroid": ["H02AB"],
    "GCSF": ["L03AA"],
}
CHAIN_NAMES = {
    0: "corticosteroid -> glucose >= 200 -> insulin",
    2: "cytotoxic -> neutrophils < 0.5 -> G-CSF",
}
CYTOTOXIC = ("L01A", "L01B", "L01C", "L01D", "L01XA")
GCSF = ("L03AA",)
COURSE_GAP_DAYS = 14
MAX_DAYS_AFTER_START = 7
N_COURSE_DAYS = 15
WBC = ("2A9900000019---52", "×10^3/μL")
NEUT = ("2A1600000019---51", "%")
PAIR_BOOT, PAIR_SEED = 1000, 20261021
DAILY_BOOT, DAILY_SEED = 1000, 20261022
CHAIN_RESAMPLING, CHAIN_SEED = 1000, 20261002
ARMS = ("real", "gen")
AVAILABILITY = {}


def _mask(codes: pd.Series, spec: list) -> np.ndarray:
    """Matches exact codes and prefixes ending in an asterisk."""
    exact = [c for c in spec if not c.endswith("*")]
    prefixes = tuple(c[:-1] for c in spec if c.endswith("*"))
    mask = codes.isin(exact).to_numpy()
    if prefixes:
        mask |= codes.str.startswith(prefixes).to_numpy()
    return mask


def _parse(frame: pd.DataFrame) -> dict:
    """Gets the values and the orders of every owner in a frame, sorted by time."""
    labs = frame.loc[frame[config.COL_TYPE] == T_LAB]
    codes = labs[config.COL_CODE].astype(str)
    results = labs[config.COL_RESULT].fillna("").astype(str)
    number = pd.to_numeric(results.str.extract(NUMBER)[0], errors="coerce").to_numpy()
    t_all, p_all = labs[config.COL_AGE].to_numpy(), labs[config.COL_PID].to_numpy()
    out = {"v": {}, "d": {}}
    for name, (spec, unit) in LABS.items():
        m = (
            _mask(codes, spec)
            & results.str.endswith(unit).to_numpy()
            & ~np.isnan(number)
        )
        order = np.lexsort((t_all[m], p_all[m]))
        out["v"][name] = (t_all[m][order], number[m][order], p_all[m][order])
    drugs = frame.loc[frame[config.COL_TYPE].isin([T_PSC, T_INJ])]
    d_codes = drugs[config.COL_CODE].astype(str)
    d_t, d_p = drugs[config.COL_AGE].to_numpy(), drugs[config.COL_PID].to_numpy()
    for name, prefixes in DRUGS.items():
        m = d_codes.str.startswith(tuple(prefixes)).to_numpy()
        order = np.lexsort((d_t[m], d_p[m]))
        out["d"][name] = (d_t[m][order], d_p[m][order])
    return out


def _pick(parsed: dict, owner):
    """Gets the values and orders of one owner."""
    v = {k: (t[p == owner], x[p == owner]) for k, (t, x, p) in parsed["v"].items()}
    d = {k: t[p == owner] for k, (t, p) in parsed["d"].items()}
    return v, d


def _any_in(orders, lo, hi) -> np.ndarray:
    """Gets, per pair of bounds, whether an order falls in (lo, hi]."""
    if not orders.size:
        return np.zeros(np.size(lo), dtype=bool)
    return np.searchsorted(orders, hi, side="right") > np.searchsorted(
        orders, lo, side="right"
    )


def _version_counts(v, d, hist_v, all_d, e64, stop) -> dict:
    """Counts starts, tests after a start, repeat tests and next days of one version."""
    out = {"start": {}, "test": {}, "retest": {}, "next_day": {}}
    for pair, (_, _, drug, _, _) in PAIRS.items():
        after = d[drug][(d[drug] > e64) & (d[drug] < stop)]
        lag = (after[0] - e64) / H if after.size else np.inf
        out["start"][pair] = np.array([lag <= w for w in START_WINDOWS], dtype=float)
    for name, (lab, hours) in ORDER_TEST.items():
        drug = DRUG_OF_TEST[name]
        orders = d[drug][(d[drug] > e64)]
        if orders.size:
            prev = _any_in(
                all_d[drug],
                orders - AT_RISK_HOURS * H,
                orders - np.timedelta64(1, "ns"),
            )
            starts = orders[~prev]
            starts = starts[starts <= stop - hours * H]
        else:
            starts = orders
        t_lab = v[lab][0]
        followed = (
            _any_in(t_lab, starts, starts + hours * H)
            if starts.size
            else np.zeros(0, bool)
        )
        out["test"][name] = np.array([starts.size, followed.sum()], dtype=float)
    for lab, classify in RETEST.items():
        t, x = v[lab]
        if t.size < 2:
            continue
        gap = (t[1:] - t[:-1]) / H
        groups = classify(x[:-1])
        bins = np.digitize(gap, GAP_EDGES)
        for g in np.unique(groups):
            out["retest"][(lab, g)] = np.bincount(
                bins[groups == g], minlength=len(GAP_EDGES) + 1
            ).astype(float)
    for pair in NEXT_DAY_PAIRS:
        out["next_day"][pair] = _next_day(pair, v, hist_v, all_d, e64)
    return out


def _next_day(pair, v, hist_v, all_d, e64) -> np.ndarray:
    """Counts the days after a day meeting the condition, by treatment that day."""
    lab, cond, drug, _, direction = PAIRS[pair]
    days = [(e64 + (k - 1) * 24 * H, e64 + k * 24 * H) for k in range(HORIZON_DAYS + 1)]
    t = np.concatenate([hist_v[lab][0], v[lab][0]])
    x = np.concatenate([hist_v[lab][1], v[lab][1]])
    last = []
    for lo, hi in days:
        sel = (t > lo) & (t <= hi)
        last.append(x[sel][-1] if sel.any() else np.nan)
    acc = np.zeros((2, 3))
    for k in range(HORIZON_DAYS):
        today, nxt = last[k], last[k + 1]
        if np.isnan(today) or np.isnan(nxt) or not cond(today):
            continue
        lo, hi = days[k]
        treated = int(_any_in(all_d[drug], np.array([lo]), np.array([hi]))[0])
        moved = nxt > today if direction == "low" else nxt < today
        acc[treated] += (1, moved, not cond(nxt))
    return acc


def _course(v, d, all_d, e64, hist_v) -> dict:
    """Gets, per pair, the pre-start value and its change in each window after a start."""
    end = e64 + HORIZON_DAYS * 24 * H
    last_start = e64 + START_WITHIN_HOURS * H
    out = {}
    for pair, (lab, cond, drug, _, _) in PAIRS.items():
        t = np.concatenate([hist_v[lab][0], v[lab][0]])
        x = np.concatenate([hist_v[lab][1], v[lab][1]])
        orders = np.unique(d[drug][(d[drug] > e64) & (d[drug] <= last_start)])
        rows = []
        for o in orders:
            if _any_in(
                all_d[drug],
                np.array([o - AT_RISK_HOURS * H]),
                np.array([o - np.timedelta64(1, "ns")]),
            )[0]:
                continue
            b = np.searchsorted(t, o, side="right") - 1
            if b < 0 or (o - t[b]) > LOOKBACK_HOURS * H or not cond(x[b]):
                continue
            row = [x[b]]
            for lo, hi in COURSE_WINDOWS:
                if o + hi * H > end:
                    row.append(np.nan)
                    continue
                sel = (t > o + lo * H) & (t <= o + hi * H)
                row.append(x[sel][-1] - x[b] if sel.any() else np.nan)
            rows.append(row)
        out[pair] = np.array(rows, dtype=float).reshape(-1, 1 + len(COURSE_WINDOWS))
    return out


def _accumulate(total: dict, part: dict, weight: float):
    """Adds one trajectory's counts with its weight."""
    for key in ("start", "test", "retest", "next_day"):
        for k, value in part[key].items():
            total[key][k] = total[key].get(k, 0) + weight * value


def _chain_values(frame: pd.DataFrame) -> dict:
    """Gets per chain quantity (times, values, owners), sorted by time within owner."""
    labs = frame.loc[frame[config.COL_TYPE] == T_LAB]
    codes = labs[config.COL_CODE].astype(str)
    results = labs[config.COL_RESULT].fillna("").astype(str)
    ages = labs[config.COL_AGE].to_numpy()
    pid = labs[config.COL_PID].to_numpy()
    out = {}
    for name, (spec, unit) in CHAIN_LABS.items():
        mask = _mask(codes, spec) & results.str.endswith(unit).to_numpy()
        v = pd.to_numeric(
            results[mask].str.extract(NUMBER)[0], errors="coerce"
        ).to_numpy()
        ok = ~np.isnan(v)
        t, vv, pp = ages[mask][ok], v[ok], pid[mask][ok]
        order = np.lexsort((t, pp))
        out[name] = (t[order], vv[order], pp[order])
    return out


def _chain_drugs(frame: pd.DataFrame) -> dict:
    """Gets per chain drug class (times, owners)."""
    drugs = frame.loc[frame[config.COL_TYPE].isin([T_PSC, T_INJ])]
    codes = drugs[config.COL_CODE].astype(str)
    ages = drugs[config.COL_AGE].to_numpy()
    pid = drugs[config.COL_PID].to_numpy()
    out = {}
    for name, p in CHAIN_DRUGS.items():
        m = codes.str.startswith(tuple(p)).to_numpy()
        order = np.lexsort((ages[m], pid[m]))
        out[name] = (ages[m][order], pid[m][order])
    return out


def _starts_from(history_orders: np.ndarray, own_orders: np.ndarray) -> np.ndarray:
    """Gets the orders with none of the class in the 48 hours before."""
    if not own_orders.size:
        return own_orders
    allt = np.sort(np.concatenate([history_orders, own_orders]))
    gaps = np.diff(allt) / np.timedelta64(1, "h")
    starts = allt[np.concatenate([[True], gaps > START_GAP_HOURS])]
    return starts[np.isin(starts, own_orders)]


def _any_within(anchors, events, low_h, high_h) -> np.ndarray:
    """Gets, per anchor, whether an event falls in (anchor + low, anchor + high]."""
    if not anchors.size or not events.size:
        return np.zeros(anchors.size, dtype=bool)
    ev = np.sort(events)
    lo = np.searchsorted(
        ev, anchors + np.timedelta64(int(low_h * 60), "m"), side="right"
    )
    hi = np.searchsorted(
        ev, anchors + np.timedelta64(int(high_h * 60), "m"), side="right"
    )
    return hi > lo


def _chains(vals: dict, drugs: dict, hist_drugs: dict) -> np.ndarray:
    """Counts starts and the two steps of each chain in one version."""
    starts = {d: _starts_from(hist_drugs[d], drugs[d]) for d in ("steroid", "chemo")}
    c = np.zeros((3, 3), dtype=np.int32)
    gt, gv = vals["Glu"]
    for a in starts["steroid"]:
        c[0, 0] += 1
        hit = gt[(gt > a) & (gt <= a + 72 * H) & (gv >= 200)]
        if hit.size:
            c[0, 1] += 1
            c[0, 2] += int(_any_within(hit[:1], drugs["insulin"], 0, 24)[0])
    wt, wv = vals["WBC"]
    nt, nv = vals["Neut%"]
    common, wi, ni = np.intersect1d(wt, nt, return_indices=True)
    anc_t = common[wv[wi] * nv[ni] / 100 < 0.5]
    for a in starts["chemo"]:
        c[2, 0] += 1
        hit = anc_t[anc_t > a]
        if hit.size:
            c[2, 1] += 1
            c[2, 2] += int(_any_within(hit[:1], drugs["GCSF"], 0, 72)[0])
    return c


def _prompt_chains(chain_vals, chain_drugs, sim, t0):
    """Counts the chains of the real future and of every trajectory."""
    e64 = np.timedelta64(t0, "ns")
    end64 = np.timedelta64(t0 + timedelta(days=HORIZON_DAYS), "ns")
    hist_drugs = {k: v[0][v[0] <= e64] for k, v in chain_drugs.items()}
    fut_vals = {
        k: tuple(x[(v[0] > e64) & (v[0] <= end64)] for x in v[:2])
        for k, v in chain_vals.items()
    }
    fut_drugs = {
        k: v[0][(v[0] > e64) & (v[0] <= end64)] for k, v in chain_drugs.items()
    }
    real = _chains(fut_vals, fut_drugs, hist_drugs)
    sim = sim.loc[~sim[config.COL_TYPE].isin(EXCLUDED_TYPES)]
    if sim.empty:
        return None
    s_vals, s_drugs = _chain_values(sim), _chain_drugs(sim)
    ids = pd.unique(sim[config.COL_PID])
    gen = np.zeros((3, 3), dtype=np.int64)
    for tid in ids:
        v = {k: tuple(x[s[2] == tid] for x in s[:2]) for k, s in s_vals.items()}
        d = {k: s[0][s[1] == tid] for k, s in s_drugs.items()}
        gen += _chains(v, d, hist_drugs)
    return real, gen, len(ids)


def _run_prompt(timeline, available_by, chain_vals, chain_drugs, day_path, t0):
    """Counts every analysis of one prompt."""
    end = t0 + timedelta(days=HORIZON_DAYS)
    usable = timeline.loc[~timeline[config.COL_TYPE].isin(EXCLUDED_TYPES)]
    ages = usable[config.COL_AGE]
    owner = timeline[config.COL_PID].iloc[0]
    stops = timeline.loc[
        timeline[config.COL_TYPE].isin([T_DSC, T_EOT])
        & (timeline[config.COL_AGE] > t0)
        & (timeline[config.COL_AGE] <= end),
        config.COL_AGE,
    ]
    e64 = np.timedelta64(t0, "ns")
    real_stop = np.timedelta64(stops.min() if len(stops) else end, "ns")
    hist_v, hist_d = _pick(_parse(usable.loc[ages <= t0]), owner)
    seen = usable.loc[(ages <= t0) & (available_by.loc[usable.index] <= t0)]
    seen_v, _ = _pick(_parse(seen), owner)
    state = {}
    for pair, (lab, cond, drug, (ref_lo, ref_hi), _) in PAIRS.items():
        t, x = seen_v[lab]
        recent = (t <= e64) & (t > e64 - 24 * H)
        at_risk = not _any_in(
            hist_d[drug], np.array([e64 - AT_RISK_HOURS * H]), np.array([e64])
        )[0]
        if not recent.any():
            group = "none"
        else:
            value = x[recent][-1]
            if cond(value):
                group = "abnormal"
            else:
                group = "reference" if ref_lo <= value < ref_hi else "other"
        state[pair] = (group, bool(at_risk))
    rv, rd = _pick(_parse(usable.loc[(ages > t0) & (ages <= end)]), owner)
    all_rd = {k: np.sort(np.concatenate([hist_d[k], rd[k]])) for k in DRUGS}
    real = _version_counts(rv, rd, hist_v, all_rd, e64, real_stop)
    real_course = {
        "course": _course(rv, rd, all_rd, e64, hist_v),
        "next_day": _next_day("CRP>10_antibiotic", rv, hist_v, all_rd, e64),
    }
    sim = pd.read_pickle(day_path)
    sim = sim.loc[(sim[config.COL_AGE] >= t0) & (sim[config.COL_AGE] <= end)].copy()
    sim.loc[sim[config.COL_AGE] == t0, config.COL_AGE] = t0 + timedelta(seconds=1)
    s_stop = (
        sim.loc[sim[config.COL_TYPE].isin([T_DSC, T_EOT])]
        .groupby(config.COL_PID)[config.COL_AGE]
        .min()
    )
    usable_s = sim.loc[~sim[config.COL_TYPE].isin(EXCLUDED_TYPES)]
    ids = pd.unique(sim[config.COL_PID])
    if not len(ids):
        return None
    weight = 1.0 / len(ids)
    sp = _parse(usable_s)
    gen = {"start": {}, "test": {}, "retest": {}, "next_day": {}}
    course_rows = {pair: [] for pair in PAIRS}
    next_acc = np.zeros((2, 3))
    for tid in ids:
        v, d = _pick(sp, tid)
        all_d = {k: np.sort(np.concatenate([hist_d[k], d[k]])) for k in DRUGS}
        stop = np.timedelta64(s_stop.get(tid, end), "ns")
        _accumulate(gen, _version_counts(v, d, hist_v, all_d, e64, stop), weight)
        for pair, rows in _course(v, d, all_d, e64, hist_v).items():
            if rows.size:
                course_rows[pair].append(rows)
        next_acc += _next_day("CRP>10_antibiotic", v, hist_v, all_d, e64) / len(ids)
    gen_course = {
        "course": {
            p: (np.concatenate(r) if r else np.zeros((0, 1 + len(COURSE_WINDOWS))))
            for p, r in course_rows.items()
        },
        "next_day": next_acc,
    }
    return {
        "state": state,
        "real": real,
        "gen": gen,
        "n_trajectories": len(ids),
        "course_real": real_course,
        "course_gen": gen_course,
        "chains": _prompt_chains(chain_vals, chain_drugs, sim, t0),
    }


def _walk_shard(shard: str) -> int:
    """Counts every prompt of one shard."""
    rows = []
    shard_dir = os.path.join(MC, shard)
    for patient in sorted(os.listdir(shard_dir)):
        patient_dir = os.path.join(shard_dir, patient)
        path = os.path.join(patient_dir, "full_timeline.pkl")
        if not os.path.exists(path):
            continue
        timeline = pd.read_pickle(path).sort_values(config.COL_AGE, kind="stable")
        pid = timeline[config.COL_PID].iloc[0]
        known = AVAILABILITY.get(pid)
        available_by = timeline[config.COL_AGE].copy()
        labs = timeline[config.COL_TYPE] == T_LAB
        if known is not None and labs.any():
            available_by.loc[labs] = (
                timeline.loc[labs, config.COL_AGE]
                .map(known)
                .fillna(timeline.loc[labs, config.COL_AGE])
            )
        usable = timeline.loc[~timeline[config.COL_TYPE].isin(EXCLUDED_TYPES)]
        chain_vals = {k: v[:2] for k, v in _chain_values(usable).items()}
        chain_drugs = {k: (v[0],) for k, v in _chain_drugs(usable).items()}
        for admission in sorted(
            d for d in os.listdir(patient_dir) if d.startswith("admission")
        ):
            admission_dir = os.path.join(patient_dir, admission)
            info_path = os.path.join(admission_dir, "admission_info.pkl")
            if not os.path.exists(info_path):
                continue
            with open(info_path, "rb") as f:
                info = pickle.load(f)
            for day_file in sorted(
                f
                for f in os.listdir(admission_dir)
                if f.startswith("day") and f.endswith(".pkl")
            ):
                day_index = int(day_file[3:-4])
                t0 = info[0].floor("D") + timedelta(
                    days=day_index, hours=TIME_OF_EVAL_HOURS
                )
                res = _run_prompt(
                    timeline,
                    available_by,
                    chain_vals,
                    chain_drugs,
                    os.path.join(admission_dir, day_file),
                    t0,
                )
                if res is None:
                    continue
                res.update(
                    {
                        "patient_number": patient,
                        "admission_id": admission,
                        "day_index": day_index,
                    }
                )
                rows.append(res)
    with open(os.path.join(WALK_DIR, f"shard_{shard}.pkl"), "wb") as f:
        pickle.dump(rows, f, protocol=4)
    return len(rows)


def run_lab_treatment():
    """Counts the pair analyses, the course after a start and the chains of every prompt."""
    avail = availability()
    AVAILABILITY.update({pid: s.droplevel(0) for pid, s in avail.groupby(level=0)})
    with ProcessPoolExecutor(max_workers=MAX_WORKERS) as executor:
        n_rows = sum(executor.map(_walk_shard, sorted(os.listdir(MC))))
    print(f"pairs: {n_rows:,} prompts")


def _load_walk() -> list:
    """Loads the per-prompt rows of the walk."""
    rows = []
    for path in sorted(glob.glob(os.path.join(WALK_DIR, "shard_*.pkl"))):
        with open(path, "rb") as f:
            rows += pickle.load(f)
    return rows


def _scaled(value, factor):
    """Multiplies every count in a nested structure."""
    if isinstance(value, dict):
        return {k: _scaled(v, factor) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return type(value)(_scaled(v, factor) for v in value)
    if isinstance(value, np.ndarray):
        return np.asarray(value, float) * factor
    return value * factor


class _Boot:
    """Patient-level multinomial resampling of per-prompt quantities."""

    def __init__(self, patients: list):
        self.names, self.index = np.unique(patients, return_inverse=True)
        rng = np.random.default_rng(PAIR_SEED)
        n = len(self.names)
        self.w = np.vstack(
            [np.ones(n)]
            + [rng.multinomial(n, np.full(n, 1 / n)) for _ in range(PAIR_BOOT)]
        )

    def totals(self, values) -> np.ndarray:
        """Sums per patient, then gets the point total and every replicate."""
        per = np.bincount(
            self.index, weights=np.asarray(values, float), minlength=len(self.names)
        )
        return self.w @ per

    def n_patients(self, mask) -> int:
        """Counts the patients with any prompt in the mask."""
        return int(np.unique(self.index[np.asarray(mask, bool)]).size)


def _interval(values) -> dict:
    """Gets the estimate and the 95% percentile interval."""
    values = np.asarray(values, float)
    reps = values[1:][np.isfinite(values[1:])]
    if not reps.size:
        return {"estimate": values[0], "low": np.nan, "high": np.nan}
    return {
        "estimate": values[0],
        "low": np.percentile(reps, 2.5),
        "high": np.percentile(reps, 97.5),
    }


def _share(num, den) -> np.ndarray:
    """Gets num / den, undefined where nothing was counted."""
    den = np.asarray(den, float)
    return np.where(den > 0, np.asarray(num, float) / np.where(den > 0, den, 1), np.nan)


def _binned_median(counts: np.ndarray) -> float:
    """Gets the median of a binned gap distribution by linear interpolation."""
    edges = np.concatenate([[0], GAP_EDGES, [168]])
    c = np.cumsum(counts)
    if c[-1] == 0:
        return np.nan
    k = np.searchsorted(c, c[-1] / 2)
    before = c[k - 1] if k > 0 else 0
    frac = (c[-1] / 2 - before) / counts[k] if counts[k] else 0
    return edges[k] + frac * (edges[k + 1] - edges[k])


def _starts(rows: list, boot: _Boot) -> pd.DataFrame:
    """Summarises the start of the treatment after the state at the prompt."""
    out = []
    for pair in PAIRS:
        for group in ("abnormal", "reference"):
            mask = np.array([r["state"][pair] == (group, True) for r in rows])
            n = boot.totals(mask)
            res = {}
            for arm in ARMS:
                for k, w in enumerate(START_WINDOWS):
                    s = boot.totals(
                        [
                            r[arm]["start"][pair][k] if m else 0
                            for r, m in zip(rows, mask)
                        ]
                    )
                    res[(arm, w)] = _share(s, n)
            for w in START_WINDOWS:
                for arm in ARMS:
                    out.append(
                        {
                            "pair": pair,
                            "group": group,
                            "hours": w,
                            "arm": arm,
                            **_interval(res[(arm, w)]),
                            "n_prompts": int(n[0]),
                            "n_patients": boot.n_patients(mask),
                        }
                    )
                ratio = _share(res[("gen", w)], res[("real", w)])
                out.append(
                    {
                        "pair": pair,
                        "group": group,
                        "hours": w,
                        "arm": "gen/real",
                        **_interval(ratio),
                        "n_prompts": int(n[0]),
                        "n_patients": boot.n_patients(mask),
                    }
                )
    return pd.DataFrame(out)


def _tests(rows: list, boot: _Boot) -> pd.DataFrame:
    """Summarises the test after a treatment start."""
    out = []
    for name in ORDER_TEST:
        res = {}
        for arm in ARMS:
            anchors = boot.totals([r[arm]["test"][name][0] for r in rows])
            followed = boot.totals([r[arm]["test"][name][1] for r in rows])
            res[arm] = _share(followed, anchors)
            out.append(
                {
                    "item": name,
                    "arm": arm,
                    **_interval(res[arm]),
                    "n_starts": float(anchors[0]),
                    "n_patients": boot.n_patients(
                        [r[arm]["test"][name][0] > 0 for r in rows]
                    ),
                }
            )
        out.append(
            {"item": name, "arm": "gen - real", **_interval(res["gen"] - res["real"])}
        )
    return pd.DataFrame(out)


def _retests(rows: list, boot: _Boot) -> pd.DataFrame:
    """Summarises the interval to the next measurement by the earlier value."""
    out = []
    groups = {}
    for r in rows:
        for arm in ARMS:
            for key in r[arm]["retest"]:
                groups.setdefault(key[0], set()).add(key[1])
    zero = np.zeros(len(GAP_EDGES) + 1)
    for lab in RETEST:
        for group in sorted(groups.get(lab, [])):
            res = {}
            for arm in ARMS:
                per_bin = np.stack(
                    [
                        boot.totals(
                            [r[arm]["retest"].get((lab, group), zero)[b] for r in rows]
                        )
                        for b in range(len(GAP_EDGES) + 1)
                    ],
                    axis=1,
                )
                medians = np.array([_binned_median(c) for c in per_bin])
                res[arm] = medians
                out.append(
                    {
                        "lab": lab,
                        "group": group,
                        "arm": arm,
                        **_interval(medians),
                        "n_pairs": float(per_bin[0].sum()),
                    }
                )
            out.append(
                {
                    "lab": lab,
                    "group": group,
                    "arm": "gen - real",
                    **_interval(res["gen"] - res["real"]),
                }
            )
    return pd.DataFrame(out)


def _next_days(rows: list, boot: _Boot) -> pd.DataFrame:
    """Summarises the day after a day meeting the condition."""
    out = []
    for pair in NEXT_DAY_PAIRS:
        for treated, label in ((0, "without order"), (1, "with order")):
            res = {}
            for arm in ARMS:
                vals = [
                    r[arm]["next_day"].get(pair, np.zeros((2, 3)))[treated]
                    for r in rows
                ]
                eligible = boot.totals([v[0] for v in vals])
                for j, measure in ((1, "moved towards"), (2, "crossed")):
                    frac = _share(boot.totals([v[j] for v in vals]), eligible)
                    res[(arm, measure)] = frac
                    out.append(
                        {
                            "pair": pair,
                            "order": label,
                            "measure": measure,
                            "arm": arm,
                            **_interval(frac),
                            "n_days": float(eligible[0]),
                            "n_patients": boot.n_patients([v[0] > 0 for v in vals]),
                        }
                    )
            for measure in ("moved towards", "crossed"):
                out.append(
                    {
                        "pair": pair,
                        "order": label,
                        "measure": measure,
                        "arm": "gen - real",
                        **_interval(res[("gen", measure)] - res[("real", measure)]),
                    }
                )
    return pd.DataFrame(out)


def run_pair_summary():
    """Summarises starts, tests, repeat tests and next days over every trajectory."""
    rows = _load_walk()
    table = trajectory_counts()
    for r in rows:
        factor = (
            r["n_trajectories"]
            / table[(r["patient_number"], r["admission_id"], int(r["day_index"]))]
        )
        for key in ("start", "test", "retest", "next_day"):
            r["gen"][key] = _scaled(r["gen"][key], factor)
    boot = _Boot([r["patient_number"] for r in rows])
    for name, fn in (
        ("start", _starts),
        ("test", _tests),
        ("retest", _retests),
        ("next_day", _next_days),
    ):
        fn(rows, boot).to_csv(os.path.join(PAIR_SUMMARY, f"{name}.csv"), index=False)
    print(f"pair summary: {len(rows):,} prompts, {len(boot.names):,} patients")


def run_daily_course_summary():
    """Summarises the course after a treatment start and the next day for CRP."""
    rows = _load_walk()
    table = trajectory_counts()
    for r in rows:
        n = table[(r["patient_number"], r["admission_id"], int(r["day_index"]))]
        r["course_gen"]["next_day"] = (
            r["course_gen"]["next_day"] * r["n_trajectories"] / n
        )
        r["n_trajectories"] = n
    patients, index = np.unique(
        [r["patient_number"] for r in rows], return_inverse=True
    )
    rng = np.random.default_rng(DAILY_SEED)
    w = np.vstack(
        [np.ones(patients.size)]
        + [
            rng.multinomial(patients.size, np.full(patients.size, 1 / patients.size))
            for _ in range(DAILY_BOOT)
        ]
    )

    def per_patient(values):
        return np.bincount(
            index, weights=np.asarray(values, float), minlength=patients.size
        )

    out = []
    pairs = sorted({p for r in rows for p in r["course_real"]["course"]})
    for pair in pairs:
        for arm in ARMS:
            for k, window in enumerate(COURSE_LABELS):
                total, count, n_rows, n_pat = [], [], 0.0, set()
                for r in rows:
                    a = r[f"course_{arm}"]["course"].get(pair)
                    weight = 1.0 if arm == "real" else 1.0 / r["n_trajectories"]
                    if a is None or not a.size:
                        total.append(0.0)
                        count.append(0.0)
                        continue
                    col = a[:, 1 + k]
                    ok = ~np.isnan(col)
                    total.append(weight * col[ok].sum())
                    count.append(weight * ok.sum())
                    n_rows += ok.sum() if arm == "real" else weight * ok.sum()
                    if ok.any():
                        n_pat.add(r["patient_number"])
                s, c = w @ per_patient(total), w @ per_patient(count)
                mean = np.where(c > 0, s / np.where(c > 0, c, 1), np.nan)
                out.append(
                    {
                        "pair": pair,
                        "arm": arm,
                        "window": window,
                        **_interval(mean),
                        "n_starts": float(n_rows),
                        "n_patients": len(n_pat),
                    }
                )
    pd.DataFrame(out).to_csv(os.path.join(DAILY_SUMMARY, "course.csv"), index=False)
    starts = [
        {
            "pair": pair,
            "real_starts": int(
                sum(len(r["course_real"]["course"][pair]) for r in rows)
            ),
        }
        for pair in pairs
    ]
    pd.DataFrame(starts).to_csv(os.path.join(DAILY_SUMMARY, "starts.csv"), index=False)
    out = []
    for treated, label in ((0, "without order"), (1, "with order")):
        for arm in ARMS:
            vals = [r[f"course_{arm}"]["next_day"][treated] for r in rows]
            eligible = w @ per_patient([v[0] for v in vals])
            for j, measure in ((1, "moved towards"), (2, "crossed")):
                k = w @ per_patient([v[j] for v in vals])
                frac = np.where(
                    eligible > 0, k / np.where(eligible > 0, eligible, 1), np.nan
                )
                out.append(
                    {
                        "pair": "CRP>10_antibiotic",
                        "order": label,
                        "measure": measure,
                        "arm": arm,
                        **_interval(frac),
                        "n_days": float(eligible[0]),
                        "n_patients": int(
                            np.unique(index[[v[0] > 0 for v in vals]]).size
                        ),
                    }
                )
    pd.DataFrame(out).to_csv(
        os.path.join(DAILY_SUMMARY, "next_day_crp.csv"), index=False
    )
    print("daily course summary written")


def run_chains_summary():
    """Summarises the two treatment chains over every trajectory."""
    table = trajectory_counts()
    patients, real, gen = [], [], []
    for r in _load_walk():
        if r["chains"] is None:
            continue
        n = table[(r["patient_number"], r["admission_id"], int(r["day_index"]))]
        patients.append(r["patient_number"])
        real.append(r["chains"][0])
        gen.append(r["chains"][1] / max(n, 1))
    patients = np.array(patients)
    real, gen = np.stack(real).astype(float), np.stack(gen).astype(float)
    codes, index = np.unique(patients, return_inverse=True)
    rng = np.random.default_rng(CHAIN_SEED)
    draws = rng.integers(0, codes.size, size=(CHAIN_RESAMPLING, codes.size))
    rows = []
    for c, name in CHAIN_NAMES.items():
        res = {}
        for who, arr in (("real", real), ("generated", gen)):
            per = np.stack(
                [
                    np.bincount(index, weights=arr[:, c, j], minlength=codes.size)
                    for j in range(3)
                ]
            )
            boot = np.stack([per[:, d].sum(axis=1) for d in draws])
            tot = per.sum(axis=1)
            for step, (num, den) in (
                ("step 1 / starts", (1, 0)),
                ("step 2 / step 1", (2, 1)),
            ):
                reps = boot[:, num] / boot[:, den]
                res[(who, step)] = (tot[num] / tot[den], reps)
                rows.append(
                    {
                        "chain": name,
                        "who": who,
                        "share": step,
                        "estimate": tot[num] / tot[den],
                        "low": np.percentile(reps, 2.5),
                        "high": np.percentile(reps, 97.5),
                        "denominator": tot[den],
                    }
                )
        for step in ("step 1 / starts", "step 2 / step 1"):
            est = res[("generated", step)][0] - res[("real", step)][0]
            reps = res[("generated", step)][1] - res[("real", step)][1]
            rows.append(
                {
                    "chain": name,
                    "who": "generated - real",
                    "share": step,
                    "estimate": est,
                    "low": np.nanpercentile(reps, 2.5),
                    "high": np.nanpercentile(reps, 97.5),
                }
            )
    pd.DataFrame(rows).to_csv(CHAINS, index=False)
    print(f"chains -> {CHAINS}")


def _neutrophil_parse(frame: pd.DataFrame) -> dict:
    """Gets, per owner, the neutrophil counts and the cytotoxic orders."""
    codes = frame[config.COL_CODE].astype(str)
    types = frame[config.COL_TYPE].to_numpy()
    results = frame[config.COL_RESULT].fillna("").astype(str)
    number = pd.to_numeric(results.str.extract(NUMBER)[0], errors="coerce").to_numpy()
    lab = types == T_LAB
    ok = ~np.isnan(number)
    w = (
        lab
        & ok
        & (codes == WBC[0]).to_numpy()
        & results.str.endswith(WBC[1]).to_numpy()
    )
    n = (
        lab
        & ok
        & (codes == NEUT[0]).to_numpy()
        & results.str.endswith(NEUT[1]).to_numpy()
    )
    c = np.isin(types, [T_PSC, T_INJ]) & codes.str.startswith(CYTOTOXIC).to_numpy()
    keep = w | n | c
    sub = pd.DataFrame(
        {
            "owner": frame[config.COL_PID].to_numpy()[keep],
            "age": frame[config.COL_AGE].to_numpy()[keep],
            "value": number[keep],
            "w": w[keep],
            "n": n[keep],
            "c": c[keep],
        }
    )
    out = {
        owner: {
            "anc": (np.array([], dtype="timedelta64[ns]"), np.array([])),
            "cyto": np.array([], dtype="timedelta64[ns]"),
        }
        for owner in pd.unique(frame[config.COL_PID])
    }
    for owner, part in sub.groupby("owner", sort=False):
        ages = part["age"].to_numpy()
        values = part["value"].to_numpy()
        wm, nm = part["w"].to_numpy(), part["n"].to_numpy()
        common, wi, ni = np.intersect1d(ages[wm], ages[nm], return_indices=True)
        out[owner] = {
            "anc": (common, values[wm][wi] * values[nm][ni] / 100),
            "cyto": np.sort(ages[part["c"].to_numpy()]),
        }
    return out


def _course_start(cyto_orders: np.ndarray, t0):
    """Gets the start of the latest course 0 to 7 days before the prompt, or None."""
    e64 = np.timedelta64(t0, "ns")
    before = cyto_orders[cyto_orders <= e64]
    if not before.size:
        return None
    gaps = np.diff(before) / D
    starts = before[np.concatenate([[True], gaps > COURSE_GAP_DAYS])]
    latest = starts[-1]
    return latest if (e64 - latest) / D <= MAX_DAYS_AFTER_START else None


def _daily_min(series: dict, start, t0, stop) -> np.ndarray:
    """Gets the lowest neutrophil count of each day after the start."""
    e64, stop = np.timedelta64(t0, "ns"), np.timedelta64(stop, "ns")
    t, v = series["anc"]
    sel = (t > e64) & (t <= stop)
    t, v = t[sel], v[sel]
    out = np.full(N_COURSE_DAYS, np.nan)
    days = np.floor((t - start) / D).astype(int)
    for d in np.unique(days):
        if 0 <= d < N_COURSE_DAYS:
            out[d] = v[days == d].min()
    return out


def _neutrophil_shard(shard: str) -> list:
    """Gets the daily lowest counts of every prompt 0 to 7 days after a course start."""
    rows = []
    shard_dir = os.path.join(MC, shard)
    for patient in sorted(os.listdir(shard_dir)):
        patient_dir = os.path.join(shard_dir, patient)
        path = os.path.join(patient_dir, "full_timeline.pkl")
        if not os.path.exists(path):
            continue
        timeline = pd.read_pickle(path).sort_values(config.COL_AGE, kind="stable")
        if not timeline[config.COL_CODE].astype(str).str.startswith(CYTOTOXIC).any():
            continue
        real_series = _neutrophil_parse(timeline)[timeline[config.COL_PID].iloc[0]]
        ages = timeline[config.COL_AGE]
        for admission in sorted(
            d for d in os.listdir(patient_dir) if d.startswith("admission")
        ):
            admission_dir = os.path.join(patient_dir, admission)
            info_path = os.path.join(admission_dir, "admission_info.pkl")
            if not os.path.exists(info_path):
                continue
            with open(info_path, "rb") as f:
                info = pickle.load(f)
            for day_file in sorted(
                f
                for f in os.listdir(admission_dir)
                if f.startswith("day") and f.endswith(".pkl")
            ):
                day_index = int(day_file[3:-4])
                t0 = info[0].floor("D") + timedelta(
                    days=day_index, hours=TIME_OF_EVAL_HOURS
                )
                start = _course_start(real_series["cyto"], t0)
                if start is None:
                    continue
                end = t0 + timedelta(days=HORIZON_DAYS)
                stops = timeline.loc[
                    timeline[config.COL_TYPE].isin([T_DSC, T_EOT])
                    & (ages > t0)
                    & (ages <= end),
                    config.COL_AGE,
                ]
                real = _daily_min(
                    real_series, start, t0, stops.min() if len(stops) else end
                )
                sim = pd.read_pickle(os.path.join(admission_dir, day_file))
                sim = sim.loc[(sim[config.COL_AGE] > t0) & (sim[config.COL_AGE] <= end)]
                s_stop = (
                    sim.loc[sim[config.COL_TYPE].isin([T_DSC, T_EOT])]
                    .groupby(config.COL_PID)[config.COL_AGE]
                    .min()
                )
                gen = [
                    _daily_min(series, start, t0, s_stop.get(tid, end))
                    for tid, series in _neutrophil_parse(sim).items()
                ]
                if not gen:
                    continue
                rows.append(
                    {
                        "patient_number": patient,
                        "admission_id": admission,
                        "day_index": day_index,
                        "real": real,
                        "gen": np.array(gen),
                    }
                )
    return rows


def _weighted_median(values: np.ndarray, weights: np.ndarray) -> float:
    """Gets the weighted median of the finite values."""
    keep = np.isfinite(values) & (weights > 0)
    values, weights = values[keep], weights[keep]
    if not values.size:
        return np.nan
    order = np.argsort(values)
    cum = np.cumsum(weights[order])
    return float(values[order][np.searchsorted(cum, cum[-1] / 2)])


def run_chemo_neutrophil():
    """Gets the median lowest neutrophil count by day after cytotoxic chemotherapy."""
    rows = []
    with ProcessPoolExecutor(max_workers=MAX_WORKERS) as executor:
        for part in executor.map(_neutrophil_shard, sorted(os.listdir(MC))):
            rows += part
    table = trajectory_counts()
    for r in rows:
        r["n_div"] = table[
            (r["patient_number"], r["admission_id"], int(r["day_index"]))
        ]
    course = []
    for day in range(N_COURSE_DAYS):
        rv = np.array([r["real"][day] for r in rows])
        gv = np.concatenate([r["gen"][:, day] for r in rows])
        gw = np.concatenate(
            [np.full(r["gen"].shape[0], 1.0 / r["n_div"]) for r in rows]
        )
        course.append(
            {
                "day": day,
                "real_median": _weighted_median(rv, np.ones_like(rv)),
                "real_n": int(np.isfinite(rv).sum()),
                "generated_median": _weighted_median(gv, gw),
                "generated_n": float(gw[np.isfinite(gv)].sum()),
            }
        )
    pd.DataFrame(course).to_csv(DAILY_COURSE, index=False)
    pd.DataFrame(
        [
            {
                "prompts": len(rows),
                "patients": len({r["patient_number"] for r in rows}),
            }
        ]
    ).to_csv(NEUTROPHIL_COHORT, index=False)
    print(f"neutrophil course: {len(rows):,} prompts after a course start")


def run():
    """Computes the intermediate results."""
    run_lab_treatment()
    run_pair_summary()
    run_daily_course_summary()
    run_chains_summary()
    run_chemo_neutrophil()
