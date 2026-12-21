"""
Classification benchmark on the 10 standard UEA datasets — SparseTSF and TimeMixer.

Matches the paper's setup (TimeMixer++ ICLR'25, §4.1.7): 10 multivariate UEA archives, metric =
**accuracy**. seq_len / enc_in / num_class are set automatically by Exp_Classification from the
data, so they are not passed here.

SparseTSF's classification head is a conv-aggregation -> flatten -> linear projection (see
models/SparseTSF.py). It imposes no period-divisibility requirement, so `period_len` is irrelevant
for this task; a nominal value is passed only to satisfy the arg parser.

TimeMixer publishes no classification settings (neither its repository nor the
Time-Series-Library ships any), so it runs with its own small long-term architecture (the ETTh1
configuration, tm_config.py) under this task's training protocol, the same rule as the local
TimeMixer imputation sweep. Its rows are labelled "local, no published config".

Learning-rate schedule (added 2026-12-04). Upstream's classification loop builds a one-cycle
schedule but never advances it, so every run above trained at learning_rate / 25 = 4e-5.
`--schedule onecycle` passes `--cls_lr_schedule onecycle`, which advances it every batch as the
other task loops do. Those runs, and repeats with other seeds (`--seeds`), go to their own log
folders, so the original table and every tool that reads `run_logs_classification/` are unchanged.
They are reported in a separate section of the same report, as a deviation from the upstream loop.

Idempotent: a dataset whose log already has an accuracy is skipped.

    venv/Scripts/python.exe benchmarks/run_classification_benchmarks.py
    venv/Scripts/python.exe benchmarks/run_classification_benchmarks.py --schedule onecycle --seeds 2021,2022,2023
    venv/Scripts/python.exe benchmarks/run_classification_benchmarks.py --update-from-logs-only
"""

import argparse

import re
import subprocess
import sys
import time
from pathlib import Path
from statistics import mean, stdev
from typing import Dict, List, Optional, Tuple

import tm_config

REPO_ROOT = Path(__file__).resolve().parent.parent
DATA_ROOT = REPO_ROOT.parent / "dataset"
LOGS_DIR = REPO_ROOT / "logs" / "run_logs_classification"
LOGS_ONECYCLE = REPO_ROOT / "logs" / "run_logs_classification_onecycle"
LOGS_SEEDS = REPO_ROOT / "logs" / "run_logs_classification_seeds"   # upstream schedule, other seeds
BASE_SEED = 2021
SCHEDULES = ["upstream", "onecycle"]
MD_PATH = REPO_ROOT / "reports" / "results_comparison_classification.md"

MODELS = ["SparseTSF", "TimeMixer"]   # both run locally
TM_ARCH = "ETTh1"   # TimeMixer architecture source (no published classification config)
DATASETS = [
    "EthanolConcentration", "FaceDetection", "Handwriting", "Heartbeat", "JapaneseVowels",
    "PEMS-SF", "SelfRegulationSCP1", "SelfRegulationSCP2", "SpokenArabicDigits",
    "UWaveGestureLibrary",
]

LEARNING_RATE = 0.001
TRAIN_EPOCHS = 30
PATIENCE = 10
BATCH_SIZE = 16
DES = "Cls"

# Published reference: average accuracy over the same 10 UEA datasets (paper §4.1.7 / Fig. 3).
PAPER_REF = {"TimeMixer++ (paper)": 75.9, "TimesNet (paper)": 73.6}


def log_path_for(ds: str, model: str = "SparseTSF", schedule: str = "upstream",
                 seed: int = BASE_SEED) -> Path:
    if schedule == "upstream" and seed == BASE_SEED:
        return LOGS_DIR / f"{model}_{ds}.log"          # the original runs, unchanged
    folder = LOGS_ONECYCLE if schedule == "onecycle" else LOGS_SEEDS
    return folder / f"{model}_{ds}_s{seed}.log"


ACC_PAT = re.compile(r"accuracy:([0-9]+(?:\.[0-9]+)?)")


def parse_log(path: Path) -> Tuple[Optional[float], Optional[float], str]:
    """-> (accuracy_pct, runtime_s, status)"""
    if not path.exists():
        return None, None, "PENDING"
    text = path.read_text(encoding="utf-8", errors="ignore")
    m = ACC_PAT.findall(text)
    if not m:
        return None, None, "RUNNING/INCOMPLETE"
    ep = re.findall(r"Epoch:\s+\d+\s+cost time:\s+([0-9]+(?:\.[0-9]+)?)", text)
    return float(m[-1]) * 100.0, (sum(float(x) for x in ep) if ep else None), "OK"


def _model_args(model: str) -> List[str]:
    if model == "SparseTSF":
        # period_len is unused by the classification head but must satisfy the parser.
        return ["--period_len", "1", "--model_type", "linear"]
    # TimeMixer's classification path embeds all channels jointly, so channel mixing is required.
    return tm_config.arch(TM_ARCH, channel_independence=0)


def run_one(ds: str, model: str, schedule: str = "upstream", seed: int = BASE_SEED) -> None:
    log = log_path_for(ds, model, schedule, seed)
    log.parent.mkdir(parents=True, exist_ok=True)
    prefix = "CLS" if model == "SparseTSF" else "CLS_TM"
    model_id = f"{prefix}_{ds}"
    extra: List[str] = []
    if schedule != "upstream" or seed != BASE_SEED:
        # distinct id, so the checkpoint folder never collides with the original run's
        model_id += f"_{'oc' if schedule == 'onecycle' else 'up'}_s{seed}"
    if schedule == "onecycle":
        extra += ["--cls_lr_schedule", "onecycle"]
    if seed != BASE_SEED:
        extra += ["--seed", str(seed)]
    cmd = [
        sys.executable, "-u", str(REPO_ROOT / "run.py"),
        "--task_name", "classification",
        "--is_training", "1",
        "--model_id", model_id,
        "--model", model,
        "--data", "UEA",
        "--root_path", str(DATA_ROOT / ds),
        "--features", "M",
        # seq_len/enc_in/num_class are overwritten by Exp_Classification from the dataset.
        "--seq_len", "96", "--pred_len", "0", "--enc_in", "1",
    ] + _model_args(model) + [
        "--learning_rate", str(LEARNING_RATE),
        "--train_epochs", str(TRAIN_EPOCHS),
        "--patience", str(PATIENCE),
        "--batch_size", str(BATCH_SIZE),
        "--num_workers", "0",
        "--des", DES,
        "--itr", "1",
    ] + extra
    print(f"\n[RUN] {model} {ds} ({schedule}, seed {seed})", flush=True)
    start = time.perf_counter()
    with log.open("w", encoding="utf-8") as f:
        subprocess.run(cmd, cwd=str(REPO_ROOT), stdout=f, stderr=subprocess.STDOUT, text=True)
    print(f"      finished in {time.perf_counter() - start:.1f}s", flush=True)


NL = chr(10)
RESULTS_START = "<!-- AUTO_CLASSIFICATION_RESULTS_START -->"
RESULTS_END = "<!-- AUTO_CLASSIFICATION_RESULTS_END -->"


def _fmt(v: Optional[float], spec: str = ".2f") -> str:
    return "-" if v is None else format(v, spec)


def update_md() -> None:
    rows = ["| Dataset | Model | Accuracy (%) | Runtime (s) | Status |", "|---|---|---:|---:|---|"]
    accs: Dict[str, List[float]] = {m: [] for m in MODELS}
    for ds in DATASETS:
        for model in MODELS:
            acc, rt, status = parse_log(log_path_for(ds, model))
            rows.append(f"| {ds} | {model} | {_fmt(acc)} | {_fmt(rt, '.1f')} | {status} |")
            if status == "OK":
                accs[model].append(acc)

    summary = ["", "**Average accuracy**", "", "| Model | Avg accuracy (%) | Datasets |",
               "|---|---:|---:|"]
    for model in MODELS:
        label = "SparseTSF (local)" if model == "SparseTSF" else "TimeMixer (local, no published config)"
        v = accs[model]
        avg = f"{sum(v) / len(v):.2f}" if v else "-"
        summary.append(f"| **{label}** | {avg} | {len(v)}/{len(DATASETS)} |")
    for name, v in PAPER_REF.items():
        summary.append(f"| _{name}_ | _{v:.1f}_ | _10_ |")

    body = NL.join(rows + summary) + NL
    text = MD_PATH.read_text(encoding="utf-8")
    si, ei = text.find(RESULTS_START), text.find(RESULTS_END)
    if si < 0 or ei < 0 or ei <= si:
        raise RuntimeError(f"Markers not found in {MD_PATH.name}")
    MD_PATH.write_text(text[: si + len(RESULTS_START)] + NL + body + text[ei:], encoding="utf-8")


SCHED_START = "<!-- AUTO_CLS_SCHEDULE_START -->"
SCHED_END = "<!-- AUTO_CLS_SCHEDULE_END -->"
SCHED_HEADER = """## Learning-rate schedule applied (deviation from the upstream loop)

Upstream's classification loop builds a one-cycle learning-rate schedule (peak `lr=0.001`, 20%
warm-up, cosine decay) but never advances it. Building it sets the rate to its starting value,
`lr / 25 = 4e-5`, and the adjustment every five epochs re-applies that value. So every run in the
table above trained at 4e-5 throughout. **One-cycle** below advances the schedule every batch, as
the long-term, short-term, imputation and anomaly loops already do (`--cls_lr_schedule onecycle`);
nothing else changes. **Upstream** is the original behaviour; its seed-2021 cells are the runs
above. All numbers are **local**. The loop still early-stops on test accuracy, so every cell is
optimistic in the same way (a sensitivity analysis, not a held-out result).

Cells are mean ± standard deviation over the seeds shown. A difference is a **finding** only if it
has the same sign on every one of three seeds and its mean exceeds twice the standard deviation of
the per-seed differences.
"""


def _acc(ds: str, model: str, schedule: str, seed: int) -> Optional[float]:
    acc, _, status = parse_log(log_path_for(ds, model, schedule, seed))
    return acc if status == "OK" else None


def _cell(vals: List[float]) -> str:
    if not vals:
        return "-"
    if len(vals) == 1:
        return f"{vals[0]:.2f}"
    return f"{mean(vals):.2f} ± {stdev(vals):.2f}"


def _seed_avgs(model: str, schedule: str, seeds: List[int]) -> Dict[int, float]:
    """Ten-dataset average per seed, for seeds with all ten datasets done."""
    out = {}
    for s in seeds:
        v = [_acc(ds, model, schedule, s) for ds in DATASETS]
        if all(x is not None for x in v):
            out[s] = sum(v) / len(v)
    return out


def update_schedule_md(seeds: List[int]) -> None:
    lines = [SCHED_HEADER, f"Seeds: {', '.join(str(s) for s in seeds)}.", "",
             "| Dataset | SparseTSF: upstream | SparseTSF: one-cycle | TimeMixer: upstream | "
             "TimeMixer: one-cycle |", "|---|---:|---:|---:|---:|"]
    for ds in DATASETS:
        cells = []
        for model in MODELS:
            for sch in SCHEDULES:
                vals = [a for a in (_acc(ds, model, sch, s) for s in seeds) if a is not None]
                cells.append(_cell(vals) + ("" if len(vals) in (0, len(seeds)) else f" ({len(vals)})"))
        lines.append(f"| {ds} | " + " | ".join(cells) + " |")
    avg_cells = []
    for model in MODELS:
        for sch in SCHEDULES:
            a = _seed_avgs(model, sch, seeds)
            avg_cells.append("**" + _cell(list(a.values())) + "**" +
                             ("" if len(a) in (0, len(seeds)) else f" ({len(a)})"))
    lines.append("| **Average (10 datasets)** | " + " | ".join(avg_cells) + " |")
    lines += ["", "**One-cycle minus upstream, ten-dataset average (points):**", "",
              "| Model | Per seed | Mean ± std | Finding? |", "|---|---|---:|---|"]
    for model in MODELS:
        up, oc = _seed_avgs(model, "upstream", seeds), _seed_avgs(model, "onecycle", seeds)
        both = [s for s in seeds if s in up and s in oc]
        d = [oc[s] - up[s] for s in both]
        per = ", ".join(f"{s}: {x:+.2f}" for s, x in zip(both, d)) or "-"
        if len(d) >= 3:
            same = all(x > 0 for x in d) or all(x < 0 for x in d)
            verdict = "yes" if same and abs(mean(d)) > 2 * stdev(d) else "no"
            ms = f"{mean(d):+.2f} ± {stdev(d):.2f}"
        else:
            verdict, ms = f"needs 3 seeds ({len(d)} so far)", (f"{mean(d):+.2f}" if d else "-")
        lines.append(f"| {model} | {per} | {ms} | {verdict} |")
    body = NL.join(lines) + NL
    text = MD_PATH.read_text(encoding="utf-8")
    if SCHED_START not in text:
        text = text.rstrip(NL) + NL + NL + SCHED_START + NL + SCHED_END + NL
    si, ei = text.find(SCHED_START), text.find(SCHED_END)
    MD_PATH.write_text(text[: si + len(SCHED_START)] + NL + body + text[ei:], encoding="utf-8")


def main() -> None:
    sys.stdout.reconfigure(line_buffering=True)
    ap = argparse.ArgumentParser()
    ap.add_argument("--schedule", choices=SCHEDULES, default="upstream")
    ap.add_argument("--seeds", default=str(BASE_SEED), help="comma-separated, e.g. 2021,2022,2023")
    ap.add_argument("--models", default=",".join(MODELS))
    ap.add_argument("--datasets", default=",".join(DATASETS))
    ap.add_argument("--update-from-logs-only", action="store_true")
    args = ap.parse_args()
    report_seeds = [BASE_SEED, 2022, 2023]

    def refresh() -> None:
        update_md()
        update_schedule_md(report_seeds)

    if args.update_from_logs_only:
        refresh()
        return
    seeds = [int(s) for s in args.seeds.split(",")]
    jobs = [(s, m, d) for s in seeds for m in args.models.split(",") for d in args.datasets.split(",")]
    for i, (seed, model, ds) in enumerate(jobs, 1):
        acc, _, status = parse_log(log_path_for(ds, model, args.schedule, seed))
        if status == "OK":
            print(f"[SKIP {i}/{len(jobs)}] {model} {ds} {args.schedule} s{seed} (done, acc={acc:.2f}%)",
                  flush=True)
            continue
        print(f"{NL}>>> [{i}/{len(jobs)}] {model} {ds} {args.schedule} s{seed} <<<", flush=True)
        run_one(ds, model, args.schedule, seed)
        refresh()
    refresh()
    print(f"{NL}[DONE] Classification benchmark complete.", flush=True)


if __name__ == "__main__":
    main()
