"""Appendix tables of the paper, generated from the result files so that no number is typed by hand.

    python3 paper/figures/make_tables.py        # writes paper/tables/*.tex

Sources: results/a13/classic.json (all nine baselines + ours: agreement, ranking, paired differences, sensitivity),
results/a13/report.json (rankings of the amendment-13 baselines, documents per perturbation type), results/a14/report.json
(flagging poor outputs, review thresholds, risk-coverage, calibration; also the main-text Table "flag"),
results/a15/report.json (SaT attribution: source ablations of the fusion and same-family bias; main-text Table "sat").

Bold marks the best value of a column and every value close to it: within RHO_TOL for correlations and pairwise
accuracies, within RATE_TOL for detection rates. Detection rates are compared among the flat-text evaluators only
(the paragraphs-given row is a different input condition), and the control column is never bold (0.50 is the target
for every evaluator). Paired differences are not ranked, so they are never bold.
"""

from __future__ import annotations

import json
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "paper/tables"
CLASSIC = json.loads((ROOT / "results/a13/classic.json").read_text())["corpora"]
REPORT = json.loads((ROOT / "results/a13/report.json").read_text())["corpora"]
QE = json.loads((ROOT / "results/a14/report.json").read_text())
RHO_TOL, RATE_TOL = 0.01, 0.02

CORPORA = {"gum": "GUM (D)", "gentle": "GENTLE (R)", "lines": "LinES test (R)", "ewt": "EWT test (R)",
           "ewtdev": "EWT dev (T)", "linesx": "LinES tr+dev (T)"}
METHODS = [("Punctuation rule", "B1 punctuation rule"), ("Length prior", "B2 length prior"),
           ("Masked LM (PuncEv)", "B3 masked LM (PuncEv)"),
           ("SaT-12l-sm output as reference", "B4 SaT-12l-sm as reference"),
           ("SaT-12l-sm probabilities", "B5 SaT-12l-sm probabilities"),
           ("Consensus M0", "B6 consensus"), ("DocAgree", "B7 DocAgree"), ("GPT-2 perplexity", "B8 GPT-2 perplexity"),
           ("Dawid-Skene", "B9 Dawid--Skene"), ("Ours", "Ours")]
SENS_METHODS = [("Punctuation rule", "B1 rule"), ("Length prior", "B2 length prior"), ("Masked LM (PuncEv)", "B3 masked LM"),
                ("SaT-12l-sm output as reference", "B4 SaT as ref."), ("SaT-12l-sm probabilities", "B5 SaT prob."),
                ("Consensus", "B6 consensus"), ("DocAgree", "B7 DocAgree"), ("GPT-2 perplexity", "B8 GPT-2"),
                ("Dawid-Skene", "B9 Dawid--Skene"), ("Ours (flat)", "Ours (flat)"),
                ("Ours (layout)", "Ours (paragraphs given)")]
NOT_COMPARED = {"Ours (layout)"}
TYPES = [("merge_terminal", "M-term"), ("merge_other_par", "M-par"), ("merge_other_inpar", "M-inpar"),
         ("split_terminal", "S-abbr"), ("split_punct", "S-punct"), ("split_nopunct", "S-none"), ("shift", "Shift"),
         ("control", "Control")]


def isnan(x) -> bool:
    return x is None or (isinstance(x, float) and math.isnan(x))


def num(x: float, sign: bool = False, digits: int = 3) -> str:
    if isnan(x):
        return "--"
    s = f"{x:+.{digits}f}" if sign else f"{x:.{digits}f}"
    return s.replace("-", "$-$")


def bold_if(text: str, on: bool) -> str:
    return f"\\textbf{{{text}}}" if on else text


def near_best(values: list, tol: float) -> list[bool]:
    """True for the best (largest) value and every value within ``tol`` of it; NaN/None never."""
    finite = [v for v in values if not isnan(v)]
    if not finite:
        return [False] * len(values)
    top = max(finite)
    return [not isnan(v) and v >= top - tol - 1e-12 for v in values]


def ci_cell(v, sign: bool = False, bold: bool = False) -> str:
    """Point estimate (optionally bold) with its 95% CI underneath."""
    p, lo, hi = v
    return f"\\shortstack{{{bold_if(num(p, sign), bold)}\\\\{{\\tiny[{num(lo, sign)}, {num(hi, sign)}]}}}}"


def write(name: str, body: str) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / name).write_text(body)


def header(cols: list[str], first: str = "Evaluator") -> list[str]:
    return ["\\begin{tabular}{l" + "c" * len(cols) + "}", "\\toprule",
            f"{first} & " + " & ".join(CORPORA[c] for c in cols) + " \\\\", "\\midrule"]


def scenario_cols(scen: str) -> list[str]:
    return [c for c in CORPORA if scen in CLASSIC[c]["scenarios"]]


def agreement(scen: str) -> str:
    cols = scenario_cols(scen)
    rows = {key: [CLASSIC[c]["scenarios"][scen]["table"].get(key) for c in cols] for key, _ in METHODS}
    best = {c: near_best([(rows[k][j] or {}).get("global_spearman", [float("nan")])[0] for k, _ in METHODS], RHO_TOL)
            for j, c in enumerate(cols)}
    lines = header(cols)
    for i, (key, label) in enumerate(METHODS):
        cells = [ci_cell(r["global_spearman"], bold=best[c][i]) if r else "--" for c, r in zip(cols, rows[key])]
        lines.append(f"{label} & " + " & ".join(cells) + " \\\\[2pt]")
    lines += ["\\bottomrule", "\\end{tabular}"]
    return "\n".join(lines) + "\n"


def within(scen: str) -> str:
    """Within-document pairwise accuracy / genre-mean Kendall tau of the segmenter ranking."""
    cols = scenario_cols(scen)
    pw, tau = {}, {}
    for key, _ in METHODS:
        for c in cols:
            sc = CLASSIC[c]["scenarios"][scen]
            row = sc["table"].get(key)
            rk = sc["ranking"].get(key) or REPORT[c]["scenarios"][scen]["ranking"].get(key)
            pw[key, c] = row["within_doc_pairwise"] if row else float("nan")
            tau[key, c] = rk["genre_tau"][0] if rk and rk.get("genre_tau") else float("nan")
    bpw = {c: near_best([pw[k, c] for k, _ in METHODS], RHO_TOL) for c in cols}
    btau = {c: near_best([tau[k, c] for k, _ in METHODS], RHO_TOL) for c in cols}
    lines = header(cols)
    for i, (key, label) in enumerate(METHODS):
        cells = [f"{bold_if(num(pw[key, c], digits=2), bpw[c][i])} / {bold_if(num(tau[key, c], digits=2), btau[c][i])}"
                 for c in cols]
        lines.append(f"{label} & " + " & ".join(cells) + " \\\\")
    lines += ["\\bottomrule", "\\end{tabular}"]
    return "\n".join(lines) + "\n"


def diffs(scen: str) -> str:
    cols = scenario_cols(scen)
    lines = header(cols, first="Ours $-$")
    for key, label in METHODS[:-1]:
        cells = []
        for c in cols:
            om = CLASSIC[c]["scenarios"][scen]["ours_minus"].get(f"Ours - {key}")
            cells.append(ci_cell(om, sign=True) if om else "--")
        lines.append(f"{label} & " + " & ".join(cells) + " \\\\[2pt]")
    lines += ["\\bottomrule", "\\end{tabular}"]
    return "\n".join(lines) + "\n"


def sensitivity(corpus: str) -> str:
    sens = CLASSIC[corpus]["sensitivity_k1"]
    docs = REPORT[corpus]["sensitivity"]["k=1"]["documents_with_type"]
    present = [(k, lab) for k, lab in SENS_METHODS if k in sens]
    value = {(k, t): sens[k].get(t, [float("nan")])[0] for k, _ in present for t, _ in TYPES}
    compared = [k for k, _ in present if k not in NOT_COMPARED]
    best = {}
    for t, _ in TYPES:
        if t == "control":
            continue
        flags = near_best([value[k, t] for k in compared], RATE_TOL)
        best.update({(k, t): f for k, f in zip(compared, flags)})
    lines = ["\\begin{tabular}{l" + "c" * len(TYPES) + "}", "\\toprule",
             "Evaluator & " + " & ".join(lab for _, lab in TYPES) + " \\\\",
             " & " + " & ".join(f"{{\\tiny $n$={docs.get(t, 0)}}}" for t, _ in TYPES) + " \\\\", "\\midrule"]
    for key, label in present:
        if key in NOT_COMPARED:
            lines.append("\\midrule")
        cells = []
        for t, _ in TYPES:
            v = value[key, t]
            if isnan(v):
                cells.append("--")
                continue
            star = "$^*$" if sens[key]["_detected"].get(t) and t != "control" else ""
            cells.append(bold_if(f"{v:.2f}", best.get((key, t), False)) + star)
        lines.append(f"{label} & " + " & ".join(cells) + " \\\\")
    lines += ["\\bottomrule", "\\end{tabular}"]
    return "\n".join(lines) + "\n"


# ------------------------------------------------------------------ amendment 14: flagging poor outputs
QE_COLS = ["ewtdev", "ewt", "gentle", "lines", "linesx", "gum"]
QE_LABEL = {"gum": "GUM (D)", "gentle": "GENTLE (R)", "lines": "LinES test (R)", "ewt": "EWT test (R)",
            "ewtdev": "EWT dev (T)", "linesx": "LinES tr+dev (T)"}
QE_SIGNALS = [("Punctuation rule", "B1 punctuation rule"), ("Length prior", "B2 length prior"),
              ("Masked LM (PuncEv)", "B3 masked LM (PuncEv)"), ("Likelihood ratio only", "LR-only (likelihood ratio)"),
              ("GPT-2 perplexity", "B8 GPT-2 perplexity"), ("Entropy", "$-$entropy"),
              ("Entropy (contested)", "$-$entropy (contested gaps)"), ("Margin", "margin"),
              ("DocAgree", "B7 DocAgree"), ("Consensus M0", "B6 consensus"), ("Dawid-Skene", "B9 Dawid--Skene"),
              ("SaT-12l-sm output as reference", "B4 SaT-12l-sm as reference"),
              ("SaT-12l-sm probabilities", "B5 SaT-12l-sm probabilities"), ("Ours", "Ours")]
MAIN_FLAG = [("Masked LM (PuncEv)", "B3 masked LM"), ("Likelihood ratio only", "LR-only"), ("GPT-2 perplexity", "B8 GPT-2"),
             ("Entropy", "$-$entropy"), ("Margin", "margin"), ("Consensus M0", "B6 consensus"),
             ("Dawid-Skene", "B9 Dawid--Skene"), ("SaT-12l-sm output as reference", "B4 SaT as ref."),
             ("SaT-12l-sm probabilities", "B5 SaT prob."), ("Ours", "Ours")]


def qe_cell(name: str, scen: str = "flat") -> dict:
    return QE["corpora"][name][scen]


def flag_main() -> str:
    """Main-text table body: AUROC of finding the worst quarter, flat text, held-out corpora."""
    cols = ["ewtdev", "linesx", "gentle", "ewt", "lines"]
    vals = {k: [qe_cell(c)["e23"][k]["auroc"][0] for c in cols] for k, _ in MAIN_FLAG}
    best = [near_best([vals[k][j] for k, _ in MAIN_FLAG], RHO_TOL) for j in range(len(cols))]
    lines = ["\\begin{tabular}{@{}lccccc@{}}", "\\toprule",
             " & EWT dev & LinES & GENTLE & EWT test & LinES \\\\",
             "Signal & (T) & tr+dev (T) & (R) & (R) & test (R) \\\\", "\\midrule"]
    for i, (k, lab) in enumerate(MAIN_FLAG):
        if k == "Ours":
            lines.append("\\midrule")
        lines.append(f"{lab} & " + " & ".join(bold_if(num(vals[k][j]), best[j][i]) for j in range(len(cols))) + " \\\\")
    p10 = [qe_cell(c)["e23"]["Ours"]["p@10"][0] for c in cols]
    base = [qe_cell(c)["base_rate"] for c in cols]
    lines += ["\\midrule", "Ours: precision@10\\% & " + " & ".join(f"{p:.2f}" for p in p10) + " \\\\",
              "Share of poor items & " + " & ".join(f"{b:.2f}" for b in base) + " \\\\", "\\bottomrule", "\\end{tabular}"]
    return "\n".join(lines) + "\n"


def flag_full(scen: str) -> str:
    cols = [c for c in QE_COLS if scen in QE["corpora"][c]]
    present = [(k, lab) for k, lab in QE_SIGNALS]
    au = {k: [qe_cell(c, scen)["e23"][k]["auroc"] for c in cols] for k, _ in present}
    ap = {k: [qe_cell(c, scen)["e23"][k]["auprc"][0] for c in cols] for k, _ in present}
    p10 = {k: [qe_cell(c, scen)["e23"][k]["p@10"][0] for c in cols] for k, _ in present}
    bau = [near_best([au[k][j][0] for k, _ in present], RHO_TOL) for j in range(len(cols))]
    bap = [near_best([ap[k][j] for k, _ in present], RHO_TOL) for j in range(len(cols))]
    bp = [near_best([p10[k][j] for k, _ in present], RATE_TOL) for j in range(len(cols))]
    lines = ["\\begin{tabular}{l" + "c" * len(cols) + "}", "\\toprule",
             "Signal & " + " & ".join(QE_LABEL[c] for c in cols) + " \\\\", "\\midrule"]
    for i, (k, lab) in enumerate(present):
        cells = []
        for j in range(len(cols)):
            a = au[k][j]
            cells.append(f"\\shortstack{{{bold_if(num(a[0]), bau[j][i])} / {bold_if(num(ap[k][j]), bap[j][i])} / "
                         f"{bold_if(num(p10[k][j], digits=2), bp[j][i])}\\\\{{\\tiny[{num(a[1])}, {num(a[2])}]}}}}")
        lines.append(f"{lab} & " + " & ".join(cells) + " \\\\[2pt]")
    rnd = [f"0.500 / {num(qe_cell(c, scen)['base_rate'])} / {qe_cell(c, scen)['base_rate']:.2f}" for c in cols]
    lines += ["\\midrule", "Random & " + " & ".join(rnd) + " \\\\", "\\bottomrule", "\\end{tabular}"]
    return "\n".join(lines) + "\n"


def folds_table() -> str:
    cols = [c for c in QE_COLS if c not in ("lines", "linesx")]
    rows = [(k, lab) for k, lab in QE_SIGNALS] + [("Random", "Random")]
    mean = {k: [qe_cell(c)["e1"][k]["mean"] for c in cols] for k, _ in rows}
    best = [near_best([mean[k][j] for k, _ in rows if k != "Random"], RHO_TOL) + [False] for j in range(len(cols))]
    lines = ["\\begin{tabular}{l" + "c" * len(cols) + "}", "\\toprule",
             "Signal & " + " & ".join(f"{QE_LABEL[c]} ({qe_cell(c)['e1']['Random']['n_folds']})" for c in cols) + " \\\\",
             "\\midrule"]
    for i, (k, lab) in enumerate(rows):
        cells = [f"{bold_if(num(mean[k][j], digits=2), best[j][i])} $\\pm$ {num(qe_cell(c)['e1'][k]['sd'], digits=2)}"
                 for j, c in enumerate(cols)]
        lines.append(f"{lab} & " + " & ".join(cells) + " \\\\")
    lines += ["\\bottomrule", "\\end{tabular}"]
    return "\n".join(lines) + "\n"


REVIEW_ROWS = [("Ours", "Ours"), ("SaT-12l-sm probabilities", "B5 SaT prob."), ("SaT-12l-sm output as reference", "B4 SaT as ref."),
               ("Consensus M0", "B6 consensus"), ("Dawid-Skene", "B9 Dawid--Skene"), ("Likelihood ratio only", "LR-only"),
               ("Masked LM (PuncEv)", "B3 masked LM")]


def review_table() -> str:
    blocks = [("gum/flat", "GUM $\\to$", ["ewtdev", "ewt", "gentle", "lines", "linesx"]), ("ewtdev/flat", "EWT dev $\\to$", ["ewt"])]
    cols = [(key, t, f"{head} {QE_LABEL[t].split(' (')[0]}") for key, head, ts in blocks for t in ts]
    lines = ["\\begin{tabular}{l" + "c" * len(cols) + "}", "\\toprule",
             "Signal & " + " & ".join(h for _, _, h in cols) + " \\\\",
             "Poor items & " + " & ".join(f"{QE['e5'][k]['tests'][t]['0.8']['Ours']['base_rate']:.2f}" for k, t, _ in cols) + " \\\\",
             "\\midrule"]
    for k, lab in REVIEW_ROWS:
        cells = []
        for key, t, _ in cols:
            v8, v9 = QE["e5"][key]["tests"][t]["0.8"][k], QE["e5"][key]["tests"][t]["0.9"][k]
            cells.append(f"{v8['review_share']:.2f} $\\to$ {v8['recall']:.2f} \\;/\\; {v9['review_share']:.2f} $\\to$ {v9['recall']:.2f}")
        lines.append(f"{lab} & " + " & ".join(cells) + " \\\\")
    lines += ["\\bottomrule", "\\end{tabular}"]
    return "\n".join(lines) + "\n"


def riskcov_table() -> str:
    cols = QE_COLS
    conf = [("Margin", "margin"), ("Entropy", "$-$entropy"), ("Entropy (contested)", "$-$entropy (contested)")]
    lines = ["\\begin{tabular}{l" + "c" * len(cols) + "}", "\\toprule",
             "Confidence & " + " & ".join(QE_LABEL[c] for c in cols) + " \\\\", "\\midrule",
             "Full coverage (risk) & " + " & ".join(num(qe_cell(c)["e4"]["Random"]["risk"][-1]) for c in cols) + " \\\\"]
    for k, lab in conf:
        lines.append(f"{lab} & " + " & ".join(ci_cell(qe_cell(c)["e4"][k]["aurc_minus_full"], sign=True) for c in cols) + " \\\\[2pt]")
    lines += ["\\bottomrule", "\\end{tabular}"]
    return "\n".join(lines) + "\n"


CAL_ROWS = [("Punctuation rule", "B1 punctuation rule"), ("Masked LM (PuncEv)", "B3 masked LM"),
            ("Likelihood ratio only", "LR-only"), ("Consensus M0", "B6 consensus"), ("Dawid-Skene", "B9 Dawid--Skene"),
            ("SaT-12l-sm output as reference", "B4 SaT as ref."), ("SaT-12l-sm probabilities", "B5 SaT prob."),
            ("Ours", "Ours")]


def calib_table() -> str:
    cols = QE_COLS
    gap = {"Ours": "Ours", "SaT-12l-sm probabilities": "SaT-12l-sm probabilities", "Masked LM (PuncEv)": "Masked LM (PuncEv)",
           "Likelihood ratio only": "Likelihood ratio only"}
    lines = ["\\begin{tabular}{l" + "c" * len(cols) + "}", "\\toprule",
             "Score & " + " & ".join(QE_LABEL[c] for c in cols) + " \\\\", "\\midrule",
             "\\multicolumn{" + str(len(cols) + 1) + "}{l}{\\emph{Item level: ECE of score vs.\\ true F1 (bin monotonicity $\\rho$)}} \\\\"]
    for k, lab in CAL_ROWS:
        lines.append(f"{lab} & " + " & ".join(f"{qe_cell(c)['e6_items'][k]['ece']:.3f} ({qe_cell(c)['e6_items'][k]['monotonic_rho']:.2f})"
                                             for c in cols) + " \\\\")
    lines += ["\\midrule", "\\multicolumn{" + str(len(cols) + 1) + "}{l}{\\emph{Gap level: ECE of boundary probabilities}} \\\\"]
    for k, lab in [("Masked LM (PuncEv)", "B3 masked LM"), ("Likelihood ratio only", "LR-only"),
                   ("SaT-12l-sm probabilities", "B5 SaT prob."), ("Ours", "Ours")]:
        lines.append(f"{lab} & " + " & ".join(f"{QE['e6_gaps'][c][gap[k]]['ece']:.4f}" for c in cols) + " \\\\")
    lines += ["\\bottomrule", "\\end{tabular}"]
    return "\n".join(lines) + "\n"

# ------------------------------------------------------------------ amendment 15: SaT attribution and family bias
SAT = json.loads((ROOT / "results/a15/report.json").read_text()) if (ROOT / "results/a15/report.json").exists() else None
SAT_B5, SAT_12, SAT_B6 = "B5 SaT-12l-sm probabilities", "SaT-12l probabilities", "B6 consensus"
SAT_MAIN = [(SAT_B5, "B5 SaT-12l-sm prob."), (SAT_12, "SaT-12l prob.\\ (our source)"),
            ("SaT + ModernBERT only", "Fused: SaT-12l + ModernBERT"), ("-SaT -ModernBERT", "Fused: probe + rules + $n$-gram"),
            ("-SaT", "Ours without SaT-12l"), ("Full", "Ours (all sources)")]
SAT_ALL = [("Full", "Ours (all sources)"), ("-SaT", "$-$ SaT-12l"), ("-ModernBERT", "$-$ ModernBERT"),
           ("-SaT -ModernBERT", "$-$ SaT $-$ ModernBERT"), ("-Probe", "$-$ probe"), ("-Rules", "$-$ rules"),
           ("-n-gram", "$-$ $n$-gram"), ("SaT + ModernBERT only", "only SaT + ModernBERT"),
           ("SaT only", "only SaT (our training)"), (SAT_12, "SaT-12l prob."), (SAT_B5, "B5 SaT-12l-sm prob."),
           (SAT_B6, "B6 consensus")]
SAT_COLS = ["ewtdev", "linesx", "gentle", "ewt", "lines", "gum"]
SYS_LABEL = [("sat", "SaT-3l-sm"), ("wtp", "WtP"), ("punkt", "Punkt"), ("stanza", "Stanza")]


def sat_cell(name: str, scen: str = "flat") -> dict:
    return SAT["corpora"][name][scen]


def sat_main() -> str:
    """Main-text table body: global Spearman of the ablations, held-out corpora, flat text + EWT dev with paragraphs."""
    cols = [("ewtdev", "flat"), ("linesx", "flat"), ("gentle", "flat"), ("ewt", "flat"), ("lines", "flat"), ("ewtdev", "nl")]
    vals = {k: [sat_cell(c, s)["subsets"]["all"]["rho"][k][0] for c, s in cols] for k, _ in SAT_MAIN}
    best = [near_best([vals[k][j] for k, _ in SAT_MAIN], RHO_TOL) for j in range(len(cols))]
    lines = ["\\begin{tabular}{@{}lcccccc@{}}", "\\toprule",
             " & \\multicolumn{5}{c}{Flat text} & Paragraphs \\\\", "\\cmidrule(lr){2-6}\\cmidrule(l){7-7}",
             "Evidence & EWT dev & LinES tr+dev & GENTLE & EWT test & LinES test & EWT dev \\\\", "\\midrule"]
    for i, (k, lab) in enumerate(SAT_MAIN):
        if k in ("SaT + ModernBERT only", "-SaT"):
            lines.append("\\midrule")
        lines.append(f"{lab} & " + " & ".join(bold_if(num(vals[k][j]), best[j][i]) for j in range(len(cols))) + " \\\\")
    lines += ["\\bottomrule", "\\end{tabular}"]
    return "\n".join(lines) + "\n"


def sat_ablation(scen: str) -> str:
    """Every variant: global Spearman (CI) / within-document pairwise accuracy / AUROC for the poor quarter."""
    cols = [c for c in SAT_COLS if scen in SAT["corpora"].get(c, {})]
    rho = {k: [sat_cell(c, scen)["subsets"]["all"]["rho"][k] for c in cols] for k, _ in SAT_ALL}
    pw = {k: [sat_cell(c, scen)["subsets"]["all"]["pairwise"][k][0] for c in cols] for k, _ in SAT_ALL}
    au = {k: [sat_cell(c, scen)["auroc"][k][0] for c in cols] for k, _ in SAT_ALL}
    br = [near_best([rho[k][j][0] for k, _ in SAT_ALL], RHO_TOL) for j in range(len(cols))]
    bp = [near_best([pw[k][j] for k, _ in SAT_ALL], RHO_TOL) for j in range(len(cols))]
    ba = [near_best([au[k][j] for k, _ in SAT_ALL], RHO_TOL) for j in range(len(cols))]
    lines = header(cols)
    for i, (k, lab) in enumerate(SAT_ALL):
        if k == SAT_12:
            lines.append("\\midrule")
        cells = [f"\\shortstack{{{bold_if(num(rho[k][j][0]), br[j][i])} / {bold_if(num(pw[k][j]), bp[j][i])} / "
                 f"{bold_if(num(au[k][j]), ba[j][i])}\\\\{{\\tiny[{num(rho[k][j][1])}, {num(rho[k][j][2])}]}}}}" for j in range(len(cols))]
        lines.append(f"{lab} & " + " & ".join(cells) + " \\\\[2pt]")
    lines += ["\\bottomrule", "\\end{tabular}"]
    return "\n".join(lines) + "\n"


SAT_CONTRASTS = [("Full - -SaT", "Ours $-$ (ours $-$ SaT)"), ("-SaT - " + SAT_B5, "(Ours $-$ SaT) $-$ B5"),
                 ("-SaT -ModernBERT - " + SAT_B5, "(Ours $-$ SaT $-$ MB) $-$ B5"), ("Full - " + SAT_B5, "Ours $-$ B5"),
                 ("Full - SaT + ModernBERT only", "Ours $-$ (SaT + MB)"), ("SaT only - " + SAT_12, "SaT: our training $-$ Platt")]


def sat_contrasts() -> str:
    cols = [c for c in SAT_COLS if "flat" in SAT["corpora"].get(c, {})]
    lines = header(cols, "Difference in $\\rho$")
    for k, lab in SAT_CONTRASTS:
        lines.append(f"{lab} & " + " & ".join(ci_cell(sat_cell(c)["subsets"]["all"]["contrasts"][k]["rho"], sign=True) for c in cols) + " \\\\[2pt]")
    lines += ["\\bottomrule", "\\end{tabular}"]
    return "\n".join(lines) + "\n"


SUB_ROWS = [("Full", "Ours"), ("-SaT", "Ours $-$ SaT"), ("-SaT -ModernBERT", "Ours $-$ SaT $-$ MB"), (SAT_12, "SaT-12l prob."),
            (SAT_B5, "B5 SaT-12l-sm prob."), (SAT_B6, "B6 consensus")]


def sat_subsets() -> str:
    cols = [c for c in SAT_COLS if "flat" in SAT["corpora"].get(c, {})]
    lines = header(cols)
    for sub, title in (("all", "All four segmenters"), ("no SaT-3l-sm", "Without SaT-3l-sm (Punkt, Stanza, WtP)"),
                       ("no SaT family", "Without the SaT family (Punkt, Stanza)")):
        lines.append("\\multicolumn{" + str(len(cols) + 1) + "}{l}{\\emph{" + title + "}} \\\\")
        vals = {k: [sat_cell(c)["subsets"][sub]["rho"][k][0] for c in cols] for k, _ in SUB_ROWS}
        best = [near_best([vals[k][j] for k, _ in SUB_ROWS], RHO_TOL) for j in range(len(cols))]
        for i, (k, lab) in enumerate(SUB_ROWS):
            lines.append(f"\\quad {lab} & " + " & ".join(bold_if(num(vals[k][j]), best[j][i]) for j in range(len(cols))) + " \\\\")
        d = [sat_cell(c)["subsets"][sub]["contrasts"]["Full - " + SAT_B5]["rho"] for c in cols]
        lines.append("\\quad Ours $-$ B5 & " + " & ".join(ci_cell(v, sign=True) for v in d) + " \\\\[2pt]")
        if sub != "no SaT family":
            lines.append("\\midrule")
    lines += ["\\bottomrule", "\\end{tabular}"]
    return "\n".join(lines) + "\n"


FAM_ROWS = [("Full", "Ours"), ("-SaT", "Ours $-$ SaT"), ("-SaT -ModernBERT", "Ours $-$ SaT $-$ MB"), (SAT_12, "SaT-12l prob."),
            (SAT_B5, "B5 SaT-12l-sm prob."), (SAT_B6, "B6 consensus")]
FAM_GAP = [(SAT_12, "SaT-12l prob."), (SAT_B5, "B5 SaT-12l-sm prob."), ("Full", "Ours"), ("-SaT", "Ours $-$ SaT"),
           ("-SaT -ModernBERT", "Ours $-$ SaT $-$ MB")]


def sat_family(name: str) -> str:
    """Family bias on one corpus (flat): item-level rank residual and undeserved wins, gap-level endorsement of
    exclusive errors and shared errors, per segmenter."""
    c = sat_cell(name)
    n = len(SYS_LABEL)
    lines = ["\\begin{tabular}{l" + "c" * n + "|" + "c" * n + "}", "\\toprule",
             " & \\multicolumn{" + str(n) + "}{c|}{Rank residual ($>0$: overrated)} & \\multicolumn{" + str(n) +
             "}{c}{Undeserved within-document wins} \\\\",
             "Evaluator & " + " & ".join(lab for _, lab in SYS_LABEL) + " & " + " & ".join(lab for _, lab in SYS_LABEL) + " \\\\", "\\midrule"]
    for k, lab in FAM_ROWS:
        lines.append(f"{lab} & " + " & ".join(num(c["rank_residual"][k][s][0], sign=True) for s, _ in SYS_LABEL) + " & " +
                     " & ".join(num(c["undeserved_wins"][k][s][0], digits=2) for s, _ in SYS_LABEL) + " \\\\")
    lines.append("Ours $-$ (ours $-$ SaT) & " + " & ".join(ci_cell(c["rank_residual_full_minus_nosat"][s], sign=True) for s, _ in SYS_LABEL) +
                 " & " + " & ".join(ci_cell(c["undeserved_full_minus_nosat"][s], sign=True) for s, _ in SYS_LABEL) + " \\\\[2pt]")
    lines += ["\\midrule",
              " & \\multicolumn{" + str(n) + "}{c|}{Endorsement of exclusive errors} & \\multicolumn{" + str(n) +
              "}{c}{Share of the segmenter's errors the evidence makes too} \\\\",
              "Evidence & " + " & ".join(f"{lab} ({c['exclusive_errors'][s]})" for s, lab in SYS_LABEL) + " & " +
              " & ".join(f"{lab} ({c['error_sharing']['Full'][s]['errors']})" for s, lab in SYS_LABEL) + " \\\\", "\\midrule"]
    for k, lab in FAM_GAP:
        lines.append(f"{lab} & " + " & ".join(num(c["endorsement"][k][s][0], digits=2) for s, _ in SYS_LABEL) + " & " +
                     " & ".join(num(c["error_sharing"][k][s]["shared"], digits=2) for s, _ in SYS_LABEL) + " \\\\")
    lines.append("Ours $-$ (ours $-$ SaT) & " + " & ".join(ci_cell(c["endorsement_full_minus_nosat"][s], sign=True) for s, _ in SYS_LABEL) +
                 " & " + " & ".join("" for _ in SYS_LABEL) + " \\\\[2pt]")
    lines += ["\\bottomrule", "\\end{tabular}"]
    return "\n".join(lines) + "\n"



if __name__ == "__main__":
    write("c_agreement_flat.tex", agreement("flat"))
    write("c_agreement_layout.tex", agreement("nl"))
    write("c_within_flat.tex", within("flat"))
    write("c_within_layout.tex", within("nl"))
    write("c_diffs_flat.tex", diffs("flat"))
    write("c_diffs_layout.tex", diffs("nl"))
    for c in ("gum", "gentle", "ewtdev", "linesx"):
        write(f"d_sensitivity_{c}.tex", sensitivity(c))
    write("flag_main.tex", flag_main())
    write("i_flag_flat.tex", flag_full("flat"))
    write("i_flag_layout.tex", flag_full("nl"))
    write("i_folds.tex", folds_table())
    write("i_review.tex", review_table())
    write("i_riskcov.tex", riskcov_table())
    write("i_calib.tex", calib_table())
    if SAT is not None:
        write("sat_main.tex", sat_main())
        write("j_ablation_flat.tex", sat_ablation("flat"))
        write("j_ablation_layout.tex", sat_ablation("nl"))
        write("j_contrasts.tex", sat_contrasts())
        write("j_subsets.tex", sat_subsets())
        write("j_family_ewtdev.tex", sat_family("ewtdev"))
    print("\n".join(sorted(p.name for p in OUT.glob("*.tex"))))
