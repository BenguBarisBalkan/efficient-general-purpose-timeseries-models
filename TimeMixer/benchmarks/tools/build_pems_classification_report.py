"""
Build the tables of reports/report_pems_classification.md from the run logs, and optionally its PDF.

The report covers what was added to SparseTSF for PEMS and for classification, and where the model
stands against SparseTSF (the previous version), TimeMixer (run locally) and the published TimeMixer
and TimeMixer++ figures. Its prose is written by hand; every number in its tables comes from here:

  REACH        which input steps reach each SparseTSF forecast step on PEMS (computed on the
               vendored model's own layers; no training)
  PEMS_SEEDS   PEMS MAE per dataset, three seeds: SparseTSF, SparseTSFPlus fixed, both channel
               context candidates, TimeMixer; published averages beside them
  PEMS_COST    trainable parameters and training time on PEMS
  PEMS_DIAG    the Phase A ridge diagnostic (reports/results_pems_gap_diagnostics.md)
  CLS_MAIN     classification per dataset, upstream vs one-cycle learning-rate schedule, three seeds
  CLS_VARIANTS the six classification heads of Section 3.12, both schedules (seed 2021)
  CLS_DIAG     the Phase A classification diagnostic (reports/results_classification_diagnostics.md)
  CLS_COST     trainable parameters and training time on classification
  CHANGES      the headline numbers of each version, with the three-seed verdicts
  FULL         the full comparison in the layout of the TimeMixer++ paper (seed 2021), with the new
               rows added

Local values (this machine, this protocol) and published values never share a cell; published
values are in italics.

    venv/Scripts/python.exe benchmarks/tools/build_pems_classification_report.py
    venv/Scripts/python.exe benchmarks/tools/build_pems_classification_report.py --pdf
"""

import argparse
import re
import sys
import types
from pathlib import Path
from statistics import mean, stdev
from typing import Dict, List, Optional, Tuple

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "benchmarks"))
sys.path.insert(0, str(REPO_ROOT / "benchmarks" / "tools"))
sys.path.insert(0, str(REPO_ROOT))

import build_progress_document as BPD  # noqa: E402
import run_classification_benchmarks as CLS  # noqa: E402
import run_pems_benchmarks as PEMS  # noqa: E402
import run_seed_repeats as SEEDS  # noqa: E402
import run_sparsetsf_plus_classification as PCLS  # noqa: E402
import run_sparsetsf_plus_suite as SUITE  # noqa: E402

MD_PATH = REPO_ROOT / "reports" / "report_pems_classification.md"
PDF_PATH = REPO_ROOT / "reports" / "report_pems_classification.pdf"
SEED_LIST = [2021, 2022, 2023]
COST_PAT = re.compile(r"Epoch:\s+\d+\s+cost time:\s+([0-9.]+)")
PARAM_PAT = re.compile(r"trainable_params:([0-9]+)")


def _read(path: Path) -> str:
    return path.read_text(encoding="utf-8", errors="ignore") if path.exists() else ""


def _ms(vals: List[Optional[float]], spec: str, expected: Optional[int] = None) -> str:
    """Mean ± std over the seeds present; the seed count is noted when below `expected`
    (default: every seed asked for)."""
    v = [x for x in vals if x is not None]
    expected = len(vals) if expected is None else expected
    if not v:
        return "—"
    s = format(v[0], spec) if len(v) == 1 else "{} ± {}".format(format(mean(v), spec), format(stdev(v), spec))
    if len(v) < expected:
        s += " ({} seed{})".format(len(v), "" if len(v) == 1 else "s")
    return s


def _seeds_done(model: str, sched: str) -> int:
    return len(CLS._seed_avgs(model, sched, SEED_LIST))


def _verdict(d: List[float]) -> str:
    if len(d) < 3:
        return "needs 3 seeds"
    same = all(x > 0 for x in d) or all(x < 0 for x in d)
    return "yes" if same and abs(mean(d)) > 2 * stdev(d) else "no"


def _train_time(text: str) -> Optional[float]:
    t = [float(x) for x in COST_PAT.findall(text)]
    return sum(t) if t else None


def _param_counts(section: str) -> Dict[str, Dict[str, int]]:
    """{dataset: {model: params}} from one section of reports/results_param_counts.md."""
    text = _read(REPO_ROOT / "reports" / "results_param_counts.md")
    sec = next((s for s in re.split(r"^## ", text, flags=re.M) if s.startswith(section)), "")
    rows = [l for l in sec.splitlines() if l.startswith("|") and not l.startswith("|---")]
    if not rows:
        return {}
    head = [h.strip() for h in rows[0].strip("|").split("|")]
    out = {}
    for l in rows[1:]:
        cells = [c.strip() for c in l.strip("|").split("|")]
        out[cells[0]] = {h: int(c.replace(",", "")) for h, c in zip(head[1:], cells[1:])
                         if c.replace(",", "").isdigit()}
    return out


# ── PEMS ─────────────────────────────────────────────────────────────────────────────────────

def reach_table() -> List[str]:
    """For each forecast step at PEMS's published period (12), the newest input step that reaches
    it other than through the window mean. Generic non-zero weights show the structure."""
    import torch
    from implementations.sparsetsf.model import Model
    torch.manual_seed(0)
    out = {}
    for period in (12, 1):
        m = Model(types.SimpleNamespace(seq_len=96, pred_len=12, enc_in=1, period_len=period,
                                        d_model=16, model_type="linear"))
        with torch.no_grad():
            for p in m.parameters():
                p.normal_()

        def core(x, m=m, period=period):          # the forward pass minus the mean subtraction
            x = x.view(1, 1, 96)
            x = m.conv1d(x) + x
            x = x.reshape(-1, m.seg_num_x, period).permute(0, 2, 1)
            return m.linear(x).permute(0, 2, 1).reshape(12)
        jac = torch.autograd.functional.jacobian(core, torch.zeros(96))
        out[period] = [(jac[h].abs() > 0).nonzero(as_tuple=False).view(-1) for h in range(12)]
    lines = ["| Forecast step | SparseTSF, period 12 (published for PEMS): newest reading used | "
             "readings it sees only through the window mean | SparseTSF, period 1 (no folding) |",
             "|---|---:|---:|---:|"]
    for h in range(12):
        s12, s1 = out[12][h], out[1][h]
        lines.append("| t+{} ({} min) | {} min before the last reading | {} | {} |".format(
            h + 1, 5 * (h + 1), 5 * (95 - int(s12.max())), 96 - len(s12),
            "{} min before".format(5 * (95 - int(s1.max())))))
    return lines


PEMS_CONFIGS = [("SparseTSF", "SparseTSF"), ("fixed", "SparseTSFPlus fixed"),
                ("chmean", "+ channel mean (candidate)"), ("chcorr", "+ channel correlation (candidate)"),
                ("TimeMixer", "TimeMixer")]


def pems_seed_table() -> List[str]:
    names = [d.name for d in PEMS.DATASETS]
    head = " | ".join(lbl for _, lbl in PEMS_CONFIGS)
    lines = ["| Dataset | {} | *TimeMixer (paper)* | *TimeMixer++ (paper)* |".format(head),
             "|---|" + "---:|" * (len(PEMS_CONFIGS) + 2)]
    for ds in names:
        cells = [_ms([SEEDS.cell("pems", c, ds, s) for s in SEED_LIST], ".2f") for c, _ in PEMS_CONFIGS]
        lines.append("| {} | {} | — | — |".format(ds, " | ".join(cells)))
    avg = [_ms([SEEDS.task_value("pems", c, s) for s in SEED_LIST], ".2f") for c, _ in PEMS_CONFIGS]
    pub = [PEMS.PAPER_REF[k]["MAE"] for k in ("TimeMixer (paper)", "TimeMixer++ (paper)")]
    lines.append("| **Mean** | {} | *{:.2f}* | *{:.2f}* |".format(
        " | ".join("**{}**".format(a) for a in avg), *pub))
    tm = [SEEDS.task_value("pems", "TimeMixer", s) for s in SEED_LIST]
    gaps = []
    for c, _ in PEMS_CONFIGS:
        v = [SEEDS.task_value("pems", c, s) for s in SEED_LIST]
        if c == "TimeMixer" or any(x is None for x in v + tm):
            gaps.append("—")
        else:
            gaps.append(_ms([100 * (a - b) / b for a, b in zip(v, tm)], ".1f").replace(" ±", "% ±") + "%")
    lines.append("| *Behind local TimeMixer* | {} | | |".format(" | ".join(gaps)))
    return lines


def pems_cost_table() -> List[str]:
    pc = _param_counts("Short-term forecasting, PEMS")
    lines = ["| Dataset | SparseTSF | SparseTSFPlus fixed | + channel correlation | TimeMixer |",
             "|---|---:|---:|---:|---:|"]
    for d in PEMS.DATASETS:
        texts = {"SparseTSF": _read(PEMS.log_path_for("SparseTSF", d)),
                 "fixed": SUITE.suite_log("pems", "fixed", d.name),
                 "chcorr": SUITE.suite_log("pems", "chcorr", d.name),
                 "TimeMixer": _read(PEMS.log_path_for("TimeMixer", d))}
        cells = []
        for k in ("SparseTSF", "fixed", "chcorr", "TimeMixer"):
            p = PARAM_PAT.findall(texts[k])
            n = int(p[0]) if p else pc.get(d.name, {}).get(k)
            t = _train_time(texts[k])
            cells.append("{} params, {}".format("—" if n is None else "{:,}".format(n),
                                                "—" if t is None else "{:.0f} s".format(t)))
        lines.append("| {} | {} |".format(d.name, " | ".join(cells)))
    return lines


def pems_diag_table() -> List[str]:
    text = _read(REPO_ROOT / "reports" / "results_pems_gap_diagnostics.md")
    sec = text.split("### Averages over the datasets above", 1)[-1].split("###", 1)[0]
    return [l for l in sec.splitlines() if l.startswith("|")]


# ── classification ───────────────────────────────────────────────────────────────────────────

def _cls_acc(ds: str, model: str, sched: str, seed: int) -> Optional[float]:
    return CLS._acc(ds, model, sched, seed)


def cls_main_table() -> List[str]:
    cols = [("SparseTSF", "upstream"), ("SparseTSF", "onecycle"), ("TimeMixer", "upstream"),
            ("TimeMixer", "onecycle")]
    label = {"upstream": "upstream schedule", "onecycle": "one-cycle schedule"}
    lines = ["| Dataset | " + " | ".join("{}: {}".format(m, label[s]) for m, s in cols) + " |",
             "|---|" + "---:|" * len(cols)]
    # Only seeds finished on every dataset of a column are shown, so each cell and the column's
    # average cover the same seeds; a seed still running is left out until it completes. The seed
    # count is noted only on cells with fewer seeds than the best-covered column.
    done = {(m, s): CLS._seed_avgs(m, s, SEED_LIST) for m, s in cols}
    exp = max(len(a) for a in done.values())
    for ds in CLS.DATASETS:
        lines.append("| {} | {} |".format(ds, " | ".join(
            _ms([_cls_acc(ds, m, s, seed) for seed in SEED_LIST if seed in done[(m, s)]], ".2f", exp)
            for m, s in cols)))
    avgs = [_ms([done[c][seed] for seed in SEED_LIST if seed in done[c]], ".2f", exp) for c in cols]
    lines.append("| **Average** | " + " | ".join("**{}**".format(a) for a in avgs) + " |")
    for ref, v in CLS.PAPER_REF.items():
        lines.append("| *{}, average* | *{:.1f}* | | | |".format(ref, v))
    return lines


def cls_effect_rows() -> List[Tuple[str, List[float]]]:
    out = []
    for m in CLS.MODELS:
        up, oc = CLS._seed_avgs(m, "upstream", SEED_LIST), CLS._seed_avgs(m, "onecycle", SEED_LIST)
        out.append((m, [oc[s] - up[s] for s in SEED_LIST if s in up and s in oc]))
    return out


def cls_variant_table() -> List[str]:
    vs = PCLS.VARIANTS
    lines = ["| Dataset | " + " | ".join(v.name for v in vs) + " |", "|---|" + "---:|" * len(vs)]
    pairs = {v.name: [] for v in vs}          # (upstream, one-cycle) where both have finished
    for ds in CLS.DATASETS:
        cells = []
        for v in vs:
            up = PCLS.parse_log(PCLS.log_path_for(ds, v, "upstream"))["acc"]
            oc = PCLS.parse_log(PCLS.log_path_for(ds, v, "onecycle"))["acc"]
            if up is not None and oc is not None:
                pairs[v.name].append((up, oc))
            cells.append("{} → {}".format("—" if up is None else "{:.2f}".format(up),
                                          "—" if oc is None else "**{:.2f}**".format(oc)))
        lines.append("| {} | {} |".format(ds, " | ".join(cells)))
    avg = []
    n = len(CLS.DATASETS)
    for v in vs:
        pr = pairs[v.name]
        if not pr:
            avg.append("—")
            continue
        cell = "{:.2f} → **{:.2f}**".format(mean(a for a, _ in pr), mean(b for _, b in pr))
        avg.append(cell if len(pr) == n else cell + " ({} of {})".format(len(pr), n))
    lines.append("| **Average over the datasets finished under both** | " + " | ".join(avg) + " |")
    return lines


def cls_diag_table() -> List[str]:
    text = _read(REPO_ROOT / "reports" / "results_classification_diagnostics.md")
    sec = text.split("<!-- AUTO_CLS_DIAG_START -->", 1)[-1].split("<!-- AUTO_CLS_DIAG_END -->", 1)[0]
    keep = []
    for l in sec.splitlines():
        if not l.startswith("|"):
            continue
        cells = [c.strip() for c in l.strip("|").split("|")]
        # drop the readout-size columns and "(c) − trained"; keep dataset, shape, accuracies
        keep.append("| " + " | ".join(cells[:6]) + " |")
    return keep


def cls_cost_table() -> List[str]:
    pc = _param_counts("Classification")
    lines = ["| Dataset | SparseTSF params | SparseTSF training time | TimeMixer params | "
             "TimeMixer training time |", "|---|---:|---:|---:|---:|"]
    for ds in CLS.DATASETS:
        cells = []
        for m in ("SparseTSF", "TimeMixer"):
            n = pc.get(ds, {}).get(m)
            t = _train_time(_read(CLS.log_path_for(ds, m, "onecycle", 2021)))
            cells += ["—" if n is None else "{:,}".format(n), "—" if t is None else "{:.0f} s".format(t)]
        lines.append("| {} | {} |".format(ds, " | ".join(cells)))
    return lines


# ── versions and the full table ──────────────────────────────────────────────────────────────

def changes_table() -> List[str]:
    lines = ["| Benchmark | Version | Value (local, mean ± std over seeds) | Change | Finding? |",
             "|---|---|---:|---:|---|"]
    vals = {c: [SEEDS.task_value("pems", c, s) for s in SEED_LIST] for c, _ in PEMS_CONFIGS}
    prev = None
    for c, lbl in (("SparseTSF", "SparseTSF (start)"), ("fixed", "SparseTSFPlus fixed (phase mixing, learned trend)"),
                   ("chcorr", "SparseTSFPlus fixed + channel correlation (candidate)"),
                   ("TimeMixer", "TimeMixer (local reference)")):
        v = vals[c]
        if prev is None or c == "TimeMixer" or any(x is None for x in v + vals[prev]):
            change, verdict = "", ""
        else:
            d = [100 * (a - b) / b for a, b in zip(v, vals[prev])]
            change = "{:+.2f}% ± {:.2f} vs previous row".format(mean(d), stdev(d))
            verdict = _verdict(d)
        lines.append("| PEMS MAE ↓ | {} | {} | {} | {} |".format(lbl, _ms(v, ".2f"), change, verdict))
        if c != "TimeMixer":
            prev = c
    for m, d in cls_effect_rows():
        up = CLS._seed_avgs(m, "upstream", SEED_LIST)
        oc = CLS._seed_avgs(m, "onecycle", SEED_LIST)
        who = "SparseTSF = SparseTSFPlus fixed" if m == "SparseTSF" else "TimeMixer (local)"
        lines.append("| Classification accuracy ↑ | {}, upstream schedule | {} | | |".format(
            who, _ms([up.get(s) for s in SEED_LIST], ".2f")))
        ch = "{:+.2f} ± {:.2f} points".format(mean(d), stdev(d)) if len(d) >= 2 else \
            ("{:+.2f} points (1 seed)".format(d[0]) if d else "")
        lines.append("| Classification accuracy ↑ | {}, one-cycle schedule | {} | {} | {} |".format(
            who, _ms([oc.get(s) for s in SEED_LIST], ".2f"), ch, _verdict(d) if d else ""))
    return lines


def _pems_metrics(version: str) -> Optional[Dict[str, float]]:
    vals = []
    for d in PEMS.DATASETS:
        t = SUITE.suite_log("pems", version, d.name)
        if "RMSE:" not in t:
            return None
        vals.append((BPD._last(BPD.MAE_PAT, t), BPD._last(BPD.MAPE_PAT, t) * 100.0,
                     BPD._last(BPD.RMSE_PAT, t)))
    return {"MAE": mean(v[0] for v in vals), "MAPE": mean(v[1] for v in vals),
            "RMSE": mean(v[2] for v in vals)}


def _cls_onecycle_avg(model: str) -> Optional[float]:
    accs = []
    for ds in CLS.DATASETS:
        if model == "SparseTSFPlus":
            # fixed SparseTSFPlus classifies with SparseTSF's own head (bitwise identical by the
            # equivalence gate); its own run is used where it exists, SparseTSF's run otherwise
            flat = {v.name: v for v in PCLS.VARIANTS}[SUITE.REUSE_CLASSIFICATION]
            own = PCLS.parse_log(PCLS.log_path_for(ds, flat, "onecycle"))["acc"]
            accs.append(own if own is not None else _cls_acc(ds, "SparseTSF", "onecycle", 2021))
        else:
            accs.append(_cls_acc(ds, model, "onecycle", 2021))
    return None if any(a is None for a in accs) else mean(accs)


def full_table() -> List[str]:
    local, published = ["TimeMixer", "SparseTSF", "SparseTSFPlus"], ["TimeMixer", "TimeMixer++"]
    rows = BPD.paper_rows(BPD.source(), local)
    out_rows = []
    cand = _pems_metrics("chcorr")
    for row in rows:
        if row[0] == "Classification accuracy (%), 10 UEA datasets":
            label, kind, vals, hb, spec = row
            out_rows.append(("Classification (%), upstream schedule (as reported 23 Oct)", kind, vals, hb, spec))
            new = {m: _cls_onecycle_avg(m) for m in local}
            new.update({k: v for k, v in vals.items() if k.startswith("pub:")})
            out_rows.append(("Classification (%), one-cycle schedule (new)", kind, new, hb, spec))
            continue
        out_rows.append(row)
        if row[0] == "RMSE" and cand is not None:
            for metric in ("MAE", "MAPE", "RMSE"):
                v = {"TimeMixer": None, "SparseTSF": None, "SparseTSFPlus": cand[metric]}
                out_rows.append(("{}{}, + channel correlation (candidate)".format(
                    metric, " (%)" if metric == "MAPE" else ""), "single", v, False, ".2f"))
    return _render(out_rows, local, published)


def _render(rows, local: List[str], published: List[str]) -> List[str]:
    """BPD.paper_table's layout, for a given list of rows."""
    cols = local + ["pub:" + m for m in published]
    n = 1 + 2 * len(cols)
    head1 = "".join('<th colspan="2">{}</th>'.format(BPD.LOCAL_LABEL[c]) for c in local) + \
        "".join('<th colspan="2" class="pub">{}<br>(paper)</th>'.format(c[4:]) for c in cols[len(local):])
    head2 = "".join("<th>MSE</th><th>MAE</th>" for _ in cols)
    out = ['<table class="paper">',
           '<thead><tr><th rowspan="2">Benchmark</th>{}</tr><tr>{}</tr></thead>'.format(head1, head2),
           "<tbody>"]
    for row in rows:
        if row[0] == "group":
            out.append('<tr class="group"><td colspan="{}">{}</td></tr>'.format(n, row[1]))
            continue
        label, kind, vals, hb, spec = row
        cells = []
        if kind == "pair":
            r_mse = BPD._ranks({m: (vals.get(m)[0] if isinstance(vals.get(m), tuple) else None)
                                for m in local}, hb)
            r_mae = BPD._ranks({m: (vals.get(m)[1] if isinstance(vals.get(m), tuple) else None)
                                for m in local}, hb)
            for c in cols:
                v = vals.get(c)
                pub = c.startswith("pub:")
                if isinstance(v, tuple):
                    cells.append("<td>{}</td><td>{}</td>".format(
                        BPD._fmt_cell(v[0], spec, r_mse.get(c), pub),
                        BPD._fmt_cell(v[1], spec, r_mae.get(c), pub)))
                else:
                    cells.append('<td colspan="2">{}</td>'.format(BPD._fmt_cell(v, spec)))
        else:
            r = BPD._ranks({m: vals.get(m) for m in local}, hb)
            for c in cols:
                cells.append('<td colspan="2">{}</td>'.format(
                    BPD._fmt_cell(vals.get(c), spec, r.get(c), c.startswith("pub:"))))
        out.append("<tr><td>{}</td>{}</tr>".format(label, "".join(cells)))
    out += ["</tbody>", "</table>"]
    return out


BLOCKS = {
    "REACH": reach_table,
    "PEMS_SEEDS": pems_seed_table,
    "PEMS_COST": pems_cost_table,
    "PEMS_DIAG": pems_diag_table,
    "CLS_MAIN": cls_main_table,
    "CLS_VARIANTS": cls_variant_table,
    "CLS_DIAG": cls_diag_table,
    "CLS_COST": cls_cost_table,
    "CHANGES": changes_table,
    "FULL": full_table,
}


def update_md() -> None:
    text = MD_PATH.read_text(encoding="utf-8")
    for key, fn in BLOCKS.items():
        start, end = "<!-- AUTO_{}_START -->".format(key), "<!-- AUTO_{}_END -->".format(key)
        si, ei = text.find(start), text.find(end)
        if si < 0 or ei < si:
            raise RuntimeError("markers for {} not found".format(key))
        text = text[: si + len(start)] + "\n\n" + "\n".join(fn()) + "\n\n" + text[ei:]
        print("[OK] {}".format(key), flush=True)
    MD_PATH.write_text(text, encoding="utf-8")


DOCX_PATH = REPO_ROOT / "reports" / "report_pems_classification.docx"


def _reference_docx(path: Path) -> None:
    """pandoc's default reference document with A4 pages, Calibri 11 pt body text, ruled tables
    with a shaded header row, and an 8 pt "TableText" paragraph style for table cells."""
    import subprocess
    import zipfile
    raw = subprocess.run(["pandoc", "--print-default-data-file", "reference.docx"],
                         capture_output=True, check=True).stdout
    tmp = path.with_suffix(".orig.docx")
    tmp.write_bytes(raw)
    with zipfile.ZipFile(tmp) as zin:
        files = {n: zin.read(n) for n in zin.namelist() if not n.endswith("/")}
    tmp.unlink()
    st = files["word/styles.xml"].decode("utf-8")
    st = re.sub(r'<w:rFonts w:asciiTheme="minorHAnsi"[^>]*/>',
                '<w:rFonts w:ascii="Calibri" w:hAnsi="Calibri" w:eastAsia="Calibri" w:cs="Calibri" />', st, count=1)
    # the default reference may use CRLF line ends, so these edits match any whitespace
    st = re.sub(r'(<w:rPrDefault>.*?)<w:sz w:val="24" />\s*<w:szCs w:val="24" />',
                r'\1<w:sz w:val="22" /><w:szCs w:val="22" />', st, count=1, flags=re.S)
    rule = '<w:{} w:val="single" w:sz="4" w:space="0" w:color="BFBFBF" />'
    borders = "<w:tblBorders>{}</w:tblBorders>".format(
        "".join(rule.format(e) for e in ("top", "bottom", "insideH")))
    st = re.sub(r'(<w:style w:type="table" w:default="1" w:styleId="Table">.*?<w:tblPr>)',
                r"\1" + borders, st, count=1, flags=re.S)
    st, n = re.subn(r'<w:tblStylePr w:type="firstRow">\s*<w:tcPr>',
                    '<w:tblStylePr w:type="firstRow"><w:rPr><w:b /></w:rPr><w:tcPr>'
                    '<w:shd w:val="clear" w:color="auto" w:fill="EDEDED" />', st, count=1)
    assert n == 1, "reference.docx: header-row style not found"
    table_text = ('<w:style w:type="paragraph" w:customStyle="1" w:styleId="TableText">'
                  '<w:name w:val="Table Text" /><w:basedOn w:val="Normal" /><w:qFormat />'
                  '<w:pPr><w:spacing w:before="20" w:after="20" /></w:pPr>'
                  '<w:rPr><w:sz w:val="16" /><w:szCs w:val="16" /></w:rPr></w:style>')
    st = st.replace("</w:styles>", table_text + "</w:styles>")
    files["word/styles.xml"] = st.encode("utf-8")
    doc = files["word/document.xml"].decode("utf-8")
    page = ('<w:pgSz w:w="11906" w:h="16838" />'
            '<w:pgMar w:top="1080" w:right="1080" w:bottom="1080" w:left="1080" '
            'w:header="708" w:footer="708" w:gutter="0" />')
    doc = re.sub(r"(<w:sectPr>)", r"\1" + page, doc, count=1)
    files["word/document.xml"] = doc.encode("utf-8")
    with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED) as zout:
        for n, b in files.items():
            zout.writestr(n, b)


def build_docx() -> None:
    """Markdown -> HTML (so the HTML tables survive) -> Word, then table cells to 8 pt."""
    import subprocess
    import zipfile
    reports = MD_PATH.parent
    html, ref = reports / "_report_pems_classification.html", reports / "_reference.docx"
    _reference_docx(ref)
    # an HTML fragment (no <title>), so Word gets no extra Title paragraph
    subprocess.run(["pandoc", str(MD_PATH), "-f", "gfm", "-t", "html5", "-o", str(html)], check=True)
    subprocess.run(["pandoc", str(html), "-f", "html", "-t", "docx", "--reference-doc", str(ref),
                    "-o", str(DOCX_PATH)], check=True)
    with zipfile.ZipFile(DOCX_PATH) as zin:
        files = {n: zin.read(n) for n in zin.namelist() if not n.endswith("/")}
    doc = files["word/document.xml"].decode("utf-8")

    def small(m):
        t = m.group(0).replace('<w:pStyle w:val="Compact" />', '<w:pStyle w:val="TableText" />')
        # cells without an explicit paragraph style get the table style too
        return re.sub(r"<w:p>(?!<w:pPr>)", '<w:p><w:pPr><w:pStyle w:val="TableText" /></w:pPr>', t)
    doc = re.sub(r"<w:tbl>.*?</w:tbl>", small, doc, flags=re.S)
    # full-width tables: A4 width minus both margins, in DXA
    doc = doc.replace('<w:tblW w:type="auto" w:w="0" />', '<w:tblW w:type="dxa" w:w="9746" />')

    def widen_first(m):
        # the HTML (paper-layout) table arrives with a fixed layout and equal columns, which
        # squeezes its row labels; give the label column a quarter of the width
        t = m.group(0)
        n = t.count("<w:gridCol ")
        if "<w:tblLayout w:type=\"fixed\" />" not in t or n < 3:
            return t
        first = 2346
        rest = (9746 - first) // (n - 1)
        grid = "<w:tblGrid>" + '<w:gridCol w:w="{}" />'.format(first) + \
            '<w:gridCol w:w="{}" />'.format(rest) * (n - 1) + "</w:tblGrid>"
        t = re.sub(r"<w:tblGrid>.*?</w:tblGrid>", grid, t, count=1, flags=re.S)
        return t.replace('<w:tblW w:type="pct" w:w="5000" />', '<w:tblW w:type="dxa" w:w="9746" />')
    doc = re.sub(r"<w:tbl>.*?</w:tbl>", widen_first, doc, flags=re.S)
    files["word/document.xml"] = doc.encode("utf-8")
    with zipfile.ZipFile(DOCX_PATH, "w", zipfile.ZIP_DEFLATED) as zout:   # no folder entries
        for n, b in files.items():
            zout.writestr(n, b)
    html.unlink()
    ref.unlink()
    print("[OK] wrote " + str(DOCX_PATH.relative_to(REPO_ROOT)), flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--pdf", action="store_true", help="also build the PDF (pandoc + Chrome/Edge)")
    ap.add_argument("--docx", action="store_true", help="also build a Word version (pandoc)")
    args = ap.parse_args()
    update_md()
    if args.pdf:
        BPD.MD_PATH, BPD.PDF_PATH = MD_PATH, PDF_PATH
        BPD.build_pdf()
    if args.docx:
        build_docx()


if __name__ == "__main__":
    main()
