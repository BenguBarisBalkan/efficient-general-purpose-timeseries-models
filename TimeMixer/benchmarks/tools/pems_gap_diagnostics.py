"""Phase A1: where does the PEMS gap between SparseTSFPlus and TimeMixer come from?

No neural network is trained and no model code is touched. Closed-form ridge regressions,
fitted on the training split with the penalty chosen on the validation split, measure how much
each source of information could add to a SparseTSF-style forecaster:

    control      each sensor's own 96 steps -> next 12, one map shared by all sensors
                 (the form of SparseTSF; must land near fixed SparseTSFPlus)
    + level      the same plus the window mean (level information SparseTSF subtracts)
    + nb k       plus the k sensors most correlated with it WITHIN THE INPUT WINDOW
                 (computed per window, so such a module would transfer between datasets)
    + fixed nb   plus 10 neighbours from training-set correlations (reference; does not transfer)
    + nonlin     level plus own history and level through 1,024 random ReLU features (a lower
                 bound on what a nonlinear per-sensor map could add; compare with + level)
    + nb + nonlin  10 per-window neighbours, level and the random features

It also measures, on first differences of the training split, whether sensor pairs correlate
most strongly at a time lag (lagged channel context).

Data handling mirrors data_provider.data_loader.Dataset_PEMS exactly: 60/20/20 split, each split
standardised with its own statistics, train/val windows at stride 1 (training is subsampled to at
most MAX_TRAIN sensor-windows), test windows at stride 12, metrics on inverse-transformed values.

Writes reports/results_pems_gap_diagnostics.md. Run from TimeMixer/:
    venv/Scripts/python.exe benchmarks/tools/pems_gap_diagnostics.py [--datasets PEMS08]
"""
import argparse
import re
import time
from pathlib import Path

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = REPO_ROOT.parent / "dataset" / "PEMS"
MD_PATH = REPO_ROOT / "reports" / "results_pems_gap_diagnostics.md"
SUITE_MD = REPO_ROOT / "reports" / "results_sparsetsf_plus_suite.md"
DATASETS = ["PEMS03", "PEMS04", "PEMS07", "PEMS08"]

SEQ, PRED = 96, 12
K_MAX = 20                 # neighbours kept per window (models use the first k)
K_FIXED = 10
D_RF = 1024                # random ReLU features
MAX_TRAIN = 2_000_000      # sensor-windows used to fit
CHUNK = 8192               # sensor-windows per batch
LAMBDAS = [1e-8, 1e-7, 1e-6, 1e-5, 1e-4, 1e-3, 1e-2, 1e-1]   # relative to the mean Gram diagonal
MAX_LAG = 12               # lag scan, steps (5 min each)
SEED = 0

# Feature layout of the main design matrix: [const | own 96 | nb_1..nb_K 96 each | level | rf D]
I_CONST = 0
I_OWN = slice(1, 1 + SEQ)
I_NB0 = 1 + SEQ
I_LEVEL = I_NB0 + K_MAX * SEQ
I_RF0 = I_LEVEL + 1
P_MAIN = I_RF0 + D_RF


def idx(*parts):
    out = []
    for p in parts:
        out.extend(range(p.start, p.stop) if isinstance(p, slice) else [p])
    return np.array(out)


def nb(k):
    return slice(I_NB0, I_NB0 + k * SEQ)


RF = slice(I_RF0, P_MAIN)
MODELS = [  # (key, label, columns)
    ("control", "control: own history (SparseTSF form)", idx(I_CONST, I_OWN)),
    ("level", "+ window level", idx(I_CONST, I_OWN, I_LEVEL)),
    ("nb5", "+ 5 neighbours (per window)", idx(I_CONST, I_OWN, nb(5))),
    ("nb10", "+ 10 neighbours (per window)", idx(I_CONST, I_OWN, nb(10))),
    ("nb20", "+ 20 neighbours (per window)", idx(I_CONST, I_OWN, nb(20))),
    ("rf", "+ level + nonlinear features (own history)", idx(I_CONST, I_OWN, I_LEVEL, RF)),
    ("nb10rf", "+ 10 neighbours + level + nonlinear", idx(I_CONST, I_OWN, nb(10), I_LEVEL, RF)),
]
FIXED_LABEL = "+ 10 neighbours (fixed, from training data)"


def load(name):
    raw = np.load(DATA_DIR / f"{name}.npz", allow_pickle=True)["data"][:, :, 0].astype(np.float64)
    n = len(raw)
    a, b = int(0.6 * n), int(0.8 * n)
    out = {}
    for flag, part in (("train", raw[:a]), ("val", raw[a:b]), ("test", raw[b:])):
        mu = part.mean(0)
        sd = part.std(0)
        sd = np.where(sd == 0, 1.0, sd)          # StandardScaler's zero-variance rule
        z = pd.DataFrame((part - mu) / sd).fillna(method="ffill").fillna(method="bfill").values
        out[flag] = (z.astype(np.float32), mu, sd)
    return out


def starts(flag, length, stride=1):
    if flag == "test":
        return np.arange((length - SEQ - PRED + 1) // 12) * 12
    return np.arange(0, length - SEQ - PRED + 1, stride)


class Featuriser:
    def __init__(self, n_ch, fixed_nb, rng):
        self.c = n_ch
        self.fixed_nb = fixed_nb                                    # (C, K_FIXED)
        self.w_rf = (rng.standard_normal((SEQ + 1, D_RF)) / np.sqrt(SEQ + 1)).astype(np.float32)
        self.b_rf = rng.uniform(-1, 1, D_RF).astype(np.float32)

    def batch(self, z, s):
        """Features for windows starting at s: returns main (N,P), fixed (N,P2), target (N,12),
        level (N,) where N = len(s) * C, rows ordered window-major."""
        w = np.stack([z[i:i + SEQ] for i in s])                    # (B, 96, C)
        y = np.stack([z[i + SEQ:i + SEQ + PRED] for i in s])        # (B, 12, C)
        m = w.mean(1)                                               # (B, C)
        xc = np.transpose(w - m[:, None, :], (0, 2, 1))             # (B, C, 96)
        yc = np.transpose(y - m[:, None, :], (0, 2, 1))             # (B, C, 12)
        bsz, c = m.shape
        xn = xc / (np.linalg.norm(xc, axis=2, keepdims=True) + 1e-6)
        corr = np.matmul(xn, np.transpose(xn, (0, 2, 1)))         # (B, C, C)
        corr[:, np.arange(c), np.arange(c)] = -np.inf
        k = min(K_MAX, c - 1)
        top = np.argpartition(-corr, k - 1, axis=2)[:, :, :k]
        order = np.argsort(-np.take_along_axis(corr, top, axis=2), axis=2)
        top = np.take_along_axis(top, order, axis=2)                # (B, C, K) best first
        bi = np.arange(bsz)[:, None, None]
        nbf = xc[bi, top]                                           # (B, C, K, 96)
        n = bsz * c
        main = np.zeros((n, P_MAIN), np.float32)
        main[:, I_CONST] = 1.0
        main[:, I_OWN] = xc.reshape(n, SEQ)
        main[:, I_NB0:I_NB0 + k * SEQ] = nbf.reshape(n, k * SEQ)
        main[:, I_LEVEL] = m.reshape(n)
        zin = np.concatenate([xc, m[:, :, None]], axis=2).reshape(n, SEQ + 1)
        main[:, RF] = np.maximum(zin @ self.w_rf + self.b_rf, 0)
        fixed = np.empty((n, 1 + SEQ + K_FIXED * SEQ), np.float32)
        fixed[:, 0] = 1.0
        fixed[:, 1:1 + SEQ] = xc.reshape(n, SEQ)
        fixed[:, 1 + SEQ:] = xc[:, self.fixed_nb].reshape(n, K_FIXED * SEQ)
        return main, fixed, yc.reshape(n, PRED), m.reshape(n)


def solve(gram, rhs, cols, lam):
    a = gram[np.ix_(cols, cols)].copy()
    d = np.arange(1, len(cols))                                    # leave the constant unpenalised
    a[d, d] += lam * a[d, d].mean()
    return np.linalg.solve(a, rhs[cols])


def lag_scan(z, fixed_nb):
    """Correlation of first differences between each sensor and its 5 fixed neighbours at lags
    -MAX_LAG..MAX_LAG (positive lag: the neighbour moves first)."""
    dz = np.diff(z, axis=0).astype(np.float64)
    dz = (dz - dz.mean(0)) / (dz.std(0) + 1e-9)
    t, c = dz.shape
    i = np.repeat(np.arange(c), 5)
    j = fixed_nb[:, :5].reshape(-1)
    lags = np.arange(-MAX_LAG, MAX_LAG + 1)
    cc = np.empty((len(lags), len(i)))
    for p0 in range(0, len(i), 256):
        ii, jj = i[p0:p0 + 256], j[p0:p0 + 256]
        for li, lag in enumerate(lags):
            if lag >= 0:   # neighbour at t, sensor at t + lag
                a, b = dz[lag:, ii], dz[:t - lag, jj]
            else:
                a, b = dz[:t + lag, ii], dz[-lag:, jj]
            cc[li, p0:p0 + 256] = (a * b).mean(0)
    best = np.abs(cc).argmax(0)
    best_lag = lags[best]
    zero = cc[MAX_LAG]
    gain = np.abs(cc[best, np.arange(len(i))]) - np.abs(zero)
    return {
        "pairs": len(i),
        "share_nonzero": float((best_lag != 0).mean()),
        "share_neighbour_leads": float((best_lag > 0).mean()),
        "median_abs_lag": float(np.median(np.abs(best_lag))),
        "corr0": float(np.abs(zero).mean()),
        "gain": float(gain.mean()),
    }


def run_dataset(name, log):
    t0 = time.time()
    rng = np.random.default_rng(SEED)
    data = load(name)
    ztr = data["train"][0]
    c = ztr.shape[1]
    corr_tr = np.corrcoef(ztr.T)
    np.fill_diagonal(corr_tr, -np.inf)
    fixed_nb = np.argsort(-corr_tr, axis=1)[:, :K_FIXED]
    feat = Featuriser(c, fixed_nb, rng)

    s_all = starts("train", len(ztr))
    stride = int(np.ceil(len(s_all) * c / MAX_TRAIN))
    s_tr = s_all[::stride]
    p2 = 1 + SEQ + K_FIXED * SEQ
    g, h = np.zeros((P_MAIN, P_MAIN)), np.zeros((P_MAIN, PRED))
    g2, h2 = np.zeros((p2, p2)), np.zeros((p2, PRED))
    per = max(1, CHUNK // c)
    for k in range(0, len(s_tr), per):
        main, fixed, tgt, _ = feat.batch(ztr, s_tr[k:k + per])
        g += (main.T @ main).astype(np.float64)
        h += (main.T @ tgt).astype(np.float64)
        g2 += (fixed.T @ fixed).astype(np.float64)
        h2 += (fixed.T @ tgt).astype(np.float64)
    log(f"{name}: fitted on {len(s_tr) * c:,} sensor-windows (window stride {stride}) "
        f"in {time.time() - t0:.0f}s")

    # Weights of every (model, lambda), zero-padded to the full feature vector.
    keys = [m[0] for m in MODELS]
    wmain = np.zeros((P_MAIN, len(MODELS) * len(LAMBDAS) * PRED), np.float32)
    wfix = np.zeros((p2, len(LAMBDAS) * PRED), np.float32)
    for mi, (_, _, cols) in enumerate(MODELS):
        for li, lam in enumerate(LAMBDAS):
            col0 = (mi * len(LAMBDAS) + li) * PRED
            wmain[cols, col0:col0 + PRED] = solve(g, h, cols, lam)
    allc = np.arange(p2)
    for li, lam in enumerate(LAMBDAS):
        wfix[:, li * PRED:(li + 1) * PRED] = solve(g2, h2, allc, lam)

    mae = {}
    for flag in ("val", "test"):
        z, mu, sd = data[flag]
        s_ev = starts(flag, len(z))
        ae_main = np.zeros(len(MODELS) * len(LAMBDAS))
        ae_fix = np.zeros(len(LAMBDAS))
        count = 0
        sd_rep, mu_rep = sd.astype(np.float32), mu.astype(np.float32)
        for k in range(0, len(s_ev), per):
            s = s_ev[k:k + per]
            main, fixed, tgt, lvl = feat.batch(z, s)
            n = len(lvl)
            sd_r = np.tile(sd_rep, len(s))[:, None]
            mu_r = np.tile(mu_rep, len(s))[:, None]
            true = (tgt + lvl[:, None]) * sd_r + mu_r
            pm = (main @ wmain).reshape(n, -1, PRED)
            pm = (pm + lvl[:, None, None]) * sd_r[:, :, None] + mu_r[:, :, None]
            ae_main += np.abs(pm - true[:, None, :]).sum(axis=(0, 2))
            pf = (fixed @ wfix).reshape(n, -1, PRED)
            pf = (pf + lvl[:, None, None]) * sd_r[:, :, None] + mu_r[:, :, None]
            ae_fix += np.abs(pf - true[:, None, :]).sum(axis=(0, 2))
            count += n * PRED
        mae[flag] = (ae_main / count).reshape(len(MODELS), len(LAMBDAS)), ae_fix / count

    rows = {}
    for mi, key in enumerate(keys):
        li = int(np.argmin(mae["val"][0][mi]))
        rows[key] = (mae["val"][0][mi, li], mae["test"][0][mi, li], LAMBDAS[li])
    li = int(np.argmin(mae["val"][1]))
    rows["fixed"] = (mae["val"][1][li], mae["test"][1][li], LAMBDAS[li])
    lags = lag_scan(ztr, fixed_nb)
    log(f"{name}: done in {time.time() - t0:.0f}s; control test MAE {rows['control'][1]:.2f}")
    return {"channels": c, "train_samples": len(s_tr) * c, "rows": rows, "lags": lags}


def suite_pems():
    """Per-dataset PEMS MAE of the trained models, read from the suite report."""
    text = SUITE_MD.read_text(encoding="utf-8")
    sec = text.split("### PEMS short-term forecasting", 1)[1]
    header = [h.strip() for h in re.search(r"^\| Dataset \|.*$", sec, re.M).group(0).strip("|").split("|")]
    out = {}
    for ds in DATASETS:
        line = re.search(rf"^\| {ds} \|.*$", sec, re.M).group(0)
        vals = [v.strip() for v in line.strip("|").split("|")]
        out[ds] = {header[i]: float(vals[i]) for i in range(1, len(header)) if vals[i] not in ("-", "")}
    return out


def write_md(results):
    ref = suite_pems()
    labels = {m[0]: m[1] for m in MODELS}
    labels["fixed"] = FIXED_LABEL
    order = ["control", "level", "nb5", "nb10", "nb20", "fixed", "rf", "nb10rf"]
    lines = [
        "# PEMS gap diagnostics (Phase A1)",
        "",
        "Where does the PEMS gap between SparseTSFPlus and TimeMixer come from? Closed-form ridge",
        "regressions measure what each source of information adds to a SparseTSF-style forecaster.",
        "No neural network is trained. All numbers are **local**. Generated by",
        "`benchmarks/tools/pems_gap_diagnostics.py`; do not edit by hand.",
        "",
        "- **Fit:** training split (subsampled to at most "
        f"{MAX_TRAIN:,} sensor-windows); squared loss; one map shared by all sensors.",
        "- **Selection:** the ridge penalty of each row is chosen on validation MAE; the test MAE is",
        "  then read once at that penalty. Splits, scaling, test stride and inverse transform follow",
        "  `Dataset_PEMS` and the exp loop exactly.",
        "- **Neighbours per window:** the k sensors whose input windows correlate most with the",
        "  sensor's own window; the regression sees their whole 96-step histories, so every lag is",
        "  available. Computed per window, a module built this way would transfer between datasets.",
        "- **Gap closed:** (control − row) / (control − TimeMixer), on test MAE. TimeMixer and",
        "  SparseTSFPlus are the trained models of the suite report (seed 2021).",
        "",
        "<!-- AUTO_PEMS_GAP_START -->",
    ]
    for ds, res in results.items():
        r = res["rows"]
        tm = ref[ds]["TimeMixer"]
        ctrl = r["control"][1]
        lines += [
            "",
            f"### {ds} ({res['channels']} sensors, {res['train_samples']:,} training sensor-windows)",
            "",
            "| Model | Val MAE | Test MAE | Test vs control | Gap to TimeMixer closed | Penalty |",
            "|---|---:|---:|---:|---:|---:|",
        ]
        for key in order:
            v, t, lam = r[key]
            gap = (ctrl - t) / (ctrl - tm) if key != "control" else 0.0
            lines.append(f"| {labels[key]} | {v:.2f} | {t:.2f} | {100 * (t / ctrl - 1):+.1f}% | "
                         f"{100 * gap:+.0f}% | {lam:g} |")
        lines.append(f"| _trained: SparseTSFPlus (fixed)_ | | _{ref[ds]['SparseTSFPlus (fixed)']:.2f}_ | | | |")
        lines.append(f"| _trained: + channel correlation_ | | _{ref[ds]['Candidate: + channel correlation']:.2f}_ | | | |")
        lines.append(f"| _trained: TimeMixer_ | | _{tm:.2f}_ | | | |")

    lines += ["", "### Averages over the datasets above", "",
              "| Model | Test MAE | Test vs control | Gap to TimeMixer closed |", "|---|---:|---:|---:|"]
    n = len(results)
    ctrl = np.mean([r["rows"]["control"][1] for r in results.values()])
    tm = np.mean([ref[d]["TimeMixer"] for d in results])
    for key in order:
        t = np.mean([r["rows"][key][1] for r in results.values()])
        gap = (ctrl - t) / (ctrl - tm) if key != "control" else 0.0
        lines.append(f"| {labels[key]} | {t:.2f} | {100 * (t / ctrl - 1):+.1f}% | {100 * gap:+.0f}% |")
    for col, lab in (("SparseTSFPlus (fixed)", "trained: SparseTSFPlus (fixed)"),
                     ("Candidate: + channel correlation", "trained: + channel correlation"),
                     ("TimeMixer", "trained: TimeMixer")):
        lines.append(f"| _{lab}_ | _{np.mean([ref[d][col] for d in results]):.2f}_ | | |")
    lines.append(f"\n({n} of {len(DATASETS)} datasets.)")

    lines += ["", "### Do sensors move together with a delay?", "",
              "Correlation of first differences between each sensor and its five most correlated",
              f"sensors (training split), at lags of −{MAX_LAG} to +{MAX_LAG} steps (5 minutes each).", "",
              "| Dataset | Pairs | Peak at a nonzero lag | Median lag of peak (steps) | Mean |corr| at lag 0 | Mean gain at best lag |",
              "|---|---:|---:|---:|---:|---:|"]
    for ds, res in results.items():
        L = res["lags"]
        lines.append(f"| {ds} | {L['pairs']:,} | {100 * L['share_nonzero']:.0f}% | {L['median_abs_lag']:.0f} | "
                     f"{L['corr0']:.3f} | {L['gain']:+.3f} |")
    lines += ["", "<!-- AUTO_PEMS_GAP_END -->", ""]
    MD_PATH.write_text("\n".join(lines), encoding="utf-8")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--datasets", default=",".join(DATASETS))
    args = ap.parse_args()

    def log(msg):
        print(time.strftime("%H:%M:%S"), msg, flush=True)

    results = {}
    for ds in args.datasets.split(","):
        results[ds] = run_dataset(ds, log)
    write_md(results)
    log(f"wrote {MD_PATH}")


if __name__ == "__main__":
    main()
