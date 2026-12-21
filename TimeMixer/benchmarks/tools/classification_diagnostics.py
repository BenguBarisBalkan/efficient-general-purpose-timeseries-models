"""Phase A2: what limits SparseTSF's classification accuracy?

No neural network is trained and no model code is touched. Two linear classifiers are fitted on
exactly the inputs the classification models see (same loader, normalisation, padding and mask),
and selected by leave-one-out on the TRAINING set only (RidgeClassifierCV, as in ROCKET):

    (a) head input   the input of SparseTSF's flatten head (series minus its mean over the padded
                     length, padded steps zeroed, GELU), flattened: is the current head limited by
                     its form or by its 30-epoch training?
    (b) conv bank    K random convolution kernels shared by all channels (ROCKET-style: lengths
                     7/9/11, random weights, bias and dilation), applied to every channel; each
                     output is pooled over the unpadded steps by its maximum and by its proportion
                     of positive values. Features = channels x K x 2. This is the structure a
                     backbone module would have; the kernels are fixed, only the readout is fitted.

(b) is repeated over three kernel draws (mean +/- std). The trained flatten head's accuracy is read
from its run logs; it is selected on test by the upstream loop, so it is an optimistic baseline.

Writes reports/results_classification_diagnostics.md. Run from TimeMixer/:
    venv/Scripts/python.exe benchmarks/tools/classification_diagnostics.py [--datasets JapaneseVowels]
"""
import argparse
import re
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.linear_model import RidgeClassifierCV
from sklearn.preprocessing import StandardScaler

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))
from data_provider.data_loader import UEAloader  # noqa: E402
from data_provider.uea import collate_fn  # noqa: E402

DATA_ROOT = REPO_ROOT.parent / "dataset"
MD_PATH = REPO_ROOT / "reports" / "results_classification_diagnostics.md"
CLS_LOGS = REPO_ROOT / "logs" / "run_logs_classification"
DATASETS = ["EthanolConcentration", "FaceDetection", "Handwriting", "Heartbeat", "JapaneseVowels",
            "PEMS-SF", "SelfRegulationSCP1", "SelfRegulationSCP2", "SpokenArabicDigits",
            "UWaveGestureLibrary"]
K = 100
SEEDS = [0, 1, 2]
ALPHAS = np.logspace(-3, 3, 10)


def load(ds):
    """Padded inputs, masks and labels exactly as Exp_Classification builds them."""
    tr = UEAloader(root_path=str(DATA_ROOT / ds), flag="TRAIN")
    te = UEAloader(root_path=str(DATA_ROOT / ds), flag="TEST")
    max_len = max(tr.max_seq_len, te.max_seq_len)
    out = []
    for d in (tr, te):
        items = [d[i] for i in range(len(d.all_IDs))]
        x, y, mask = collate_fn(items, max_len=max_len)
        out.append((x.float(), y.view(-1).long().numpy(), mask.bool()))
    return out, max_len, len(tr.class_names)


def head_input(x, mask):
    """Input of SparseTSF's flatten head with the aggregating kernel at identity."""
    xc = x - x.mean(dim=1, keepdim=True)                       # mean over the padded length
    xc = xc * mask.unsqueeze(-1).float()
    return F.gelu(xc).reshape(len(x), -1).numpy()


def make_kernels(max_len, seed):
    rng = np.random.default_rng(seed)
    ks = []
    for _ in range(K):
        length = int(rng.choice([7, 9, 11]))
        w = rng.standard_normal(length)
        w -= w.mean()
        top = np.log2(max(1.0, (max_len - 1) / (length - 1)))
        dil = int(2 ** rng.uniform(0, top))
        ks.append((torch.tensor(w, dtype=torch.float32).view(1, 1, -1), float(rng.uniform(-1, 1)), dil))
    return ks


def conv_features(x, mask, kernels):
    """Max and proportion of positive values of each kernel's output, per channel, over the
    unpadded steps. x: (N, L, C) -> (N, C * K * 2)."""
    n, length, c = x.shape
    flat = x.permute(0, 2, 1).reshape(n * c, 1, length)
    m = mask.unsqueeze(1).expand(n, c, length).reshape(n * c, length)
    valid = m.sum(1).clamp(min=1).float()
    feats = np.empty((n * c, 2 * len(kernels)), np.float32)
    with torch.no_grad():
        for k, (w, b, dil) in enumerate(kernels):
            pad = (w.shape[-1] - 1) * dil // 2
            out = F.conv1d(flat, w, padding=pad, dilation=dil).squeeze(1)[:, :length] + b
            feats[:, 2 * k] = out.masked_fill(~m, float("-inf")).max(1).values.numpy()
            feats[:, 2 * k + 1] = (((out > 0) & m).sum(1).float() / valid).numpy()
    return feats.reshape(n, c * 2 * len(kernels))


def fit_score(xtr, ytr, xte, yte):
    scaler = StandardScaler().fit(xtr)
    clf = RidgeClassifierCV(alphas=ALPHAS).fit(scaler.transform(xtr), ytr)
    return 100.0 * (clf.predict(scaler.transform(xte)) == yte).mean(), clf.alpha_


def logged_accuracy(ds):
    path = CLS_LOGS / f"SparseTSF_{ds}.log"
    if not path.exists():
        return None
    hits = re.findall(r"accuracy:\s*([0-9.]+)", path.read_text(encoding="utf-8", errors="ignore"))
    return 100.0 * float(hits[-1]) if hits else None


def run_dataset(ds, log):
    t0 = time.time()
    torch.set_num_threads(max(1, torch.get_num_threads()))
    ((xtr, ytr, mtr), (xte, yte, mte)), max_len, n_cls = load(ds)
    c = xtr.shape[2]
    fa_tr, fa_te = head_input(xtr, mtr), head_input(xte, mte)
    acc_a, alpha_a = fit_score(fa_tr, ytr, fa_te, yte)
    accs, accs_c = [], []
    for seed in SEEDS:
        ks = make_kernels(max_len, seed)
        fb_tr, fb_te = conv_features(xtr, mtr, ks), conv_features(xte, mte, ks)
        accs.append(fit_score(fb_tr, ytr, fb_te, yte)[0])
        accs_c.append(fit_score(np.hstack([fa_tr, fb_tr]), ytr, np.hstack([fa_te, fb_te]), yte)[0])
    res = {
        "channels": c, "length": max_len, "classes": n_cls, "train": len(ytr), "test": len(yte),
        "trained": logged_accuracy(ds), "a": acc_a, "alpha_a": alpha_a,
        "b": float(np.mean(accs)), "b_std": float(np.std(accs)), "b_runs": accs,
        "c": float(np.mean(accs_c)), "c_std": float(np.std(accs_c)),
        "head_flat": c * max_len * n_cls + n_cls, "head_bank": c * 2 * K * n_cls + n_cls,
        "seconds": time.time() - t0,
    }
    log(f"{ds}: trained {res['trained']}, (a) {acc_a:.2f}, (b) {res['b']:.2f} ± {res['b_std']:.2f}, "
        f"(c) {res['c']:.2f} ± {res['c_std']:.2f} in {res['seconds']:.0f}s")
    return res


def write_md(results):
    lines = [
        "# Classification diagnostics (Phase A2)",
        "",
        "What limits SparseTSF's classification accuracy? Two linear classifiers are fitted on the",
        "inputs the classification models see, and selected by leave-one-out on the training set",
        "only. No neural network is trained. All numbers are **local**. Generated by",
        "`benchmarks/tools/classification_diagnostics.py`; do not edit by hand.",
        "",
        "- **Trained flatten head:** SparseTSF's run logs. The upstream loop early-stops on the test",
        "  split, so this column is optimistic; the two diagnostics never see test labels while fitting.",
        "- **(a) Head input, ridge:** the flatten head's own input, with a well-regularised linear",
        "  classifier. Separates the head's form from its training.",
        f"- **(b) Convolution bank:** {K} random kernels shared by all channels, pooled per channel by",
        "  maximum and proportion of positive values over unpadded steps (ROCKET-style), then the same",
        f"  classifier. Mean ± std over {len(SEEDS)} kernel draws. The kernels are fixed; the trainable",
        "  part is the linear readout, whose size grows with channels × kernels, not with length.",
        "- **(c) Both (follow-up, not pre-registered):** the features of (a) and (b) side by side, so",
        "  the readout can use position (flatten) and shape (pooled kernels) together. Added after (b)",
        "  lost on time-locked recordings (FaceDetection, PEMS-SF, SelfRegulationSCP1).",
        "",
        "<!-- AUTO_CLS_DIAG_START -->",
        "",
        "| Dataset | Channels × length, classes | Trained flatten head | (a) Head input, ridge | (b) Convolution bank | (c) Both | (c) − trained | Readout size: flatten | Readout size: bank |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for ds, r in results.items():
        tr = r["trained"]
        diff = f"{r['c'] - tr:+.1f}" if tr is not None else "-"
        trs = f"{tr:.2f}" if tr is not None else "-"
        lines.append(f"| {ds} | {r['channels']} × {r['length']}, {r['classes']} | {trs} | {r['a']:.2f} | "
                     f"{r['b']:.2f} ± {r['b_std']:.2f} | {r['c']:.2f} ± {r['c_std']:.2f} | {diff} | "
                     f"{r['head_flat']:,} | {r['head_bank']:,} |")
    have = [r for r in results.values() if r["trained"] is not None]
    if have:
        lines.append(
            f"| **Average ({len(have)} datasets)** | | **{np.mean([r['trained'] for r in have]):.2f}** | "
            f"**{np.mean([r['a'] for r in have]):.2f}** | **{np.mean([r['b'] for r in have]):.2f}** | "
            f"**{np.mean([r['c'] for r in have]):.2f}** | "
            f"**{np.mean([r['c'] - r['trained'] for r in have]):+.1f}** | | |")
    lines += [
        "",
        "Per-draw accuracies of (b): " + "; ".join(
            f"{ds} " + "/".join(f"{a:.1f}" for a in r["b_runs"]) for ds, r in results.items()),
        "",
        "<!-- AUTO_CLS_DIAG_END -->",
        "",
    ]
    MD_PATH.write_text("\n".join(lines), encoding="utf-8")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--datasets", default=",".join(DATASETS))
    args = ap.parse_args()

    def log(msg):
        print(time.strftime("%H:%M:%S"), msg, flush=True)

    results = {ds: run_dataset(ds, log) for ds in args.datasets.split(",")}
    write_md(results)
    log(f"wrote {MD_PATH}")


if __name__ == "__main__":
    main()
