"""Amendment 14 (post-hoc, P; no decisions): the evaluator's score used as a quality-estimation signal beyond
correlation, and cheap confidence scores (PREREGISTRATION amendment 14).

  scores   CPU  item scores of every signal on every corpus and scenario: ours, B1-B9 (as amendment 13), the
                likelihood-ratio-only evidence, entropy, margin -> results/a14/item_scores.npz (+ per-gap probabilities)
  analyze  CPU  E1 per-fold Spearman, E2 bottom-k flagging, E3 AUROC/AUPRC, E4 risk-coverage, E5 review threshold
                transferred from a development corpus, E6 calibration, E7 summary of the new signals, E8 complementarity
                -> results/a14/{report.json, summary.md, curves.npz}

    python -m src.a14_qe --stage all --bootstrap 1000 --threads 16

Every score was frozen before; the two new signals are fitted on GUM train only (LR-only) or not fitted at all
(entropy, margin). Orientation everywhere: higher = better predicted quality. Items are document-major, four
systems per document (SYSTEMS order), as in every amendment-6 artifact.
"""

from __future__ import annotations

import argparse
import json
import math
import pickle
import time
import warnings
from pathlib import Path

import numpy as np
from scipy.stats import rankdata

from .quality_agreement import tie_exact

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results/a14"
SCORES = RESULTS / "item_scores.npz"
N_SYS = 4
SAT_INDEX = 1                                    # SYSTEMS = ("punkt", "sat", "stanza", "wtp"); "sat" = SaT-3l-sm
SEED = 20261102
NAMES = ("gum", "gentle", "lines", "ewt", "ewtdev", "linesx")
LABEL = {"gum": "GUM (D)", "gentle": "GENTLE (R)", "lines": "LinES test (R)", "ewt": "EWT test (R)",
         "ewtdev": "EWT dev (T)", "linesx": "LinES tr+dev (T)"}
BASELINES = ("Punctuation rule", "Length prior", "Masked LM (PuncEv)", "SaT-12l-sm output as reference",
             "SaT-12l-sm probabilities", "Consensus M0", "DocAgree", "GPT-2 perplexity", "Dawid-Skene")
NEW = ("Likelihood ratio only", "Entropy", "Entropy (contested)", "Margin")
SIGNALS = ("Ours",) + BASELINES + NEW
E7_ROWS = ("Ours", "Likelihood ratio only", "Masked LM (PuncEv)", "GPT-2 perplexity", "Entropy", "Entropy (contested)",
           "Margin")
F1_SCALE = ("Ours", "Punctuation rule", "Masked LM (PuncEv)", "SaT-12l-sm output as reference",
            "SaT-12l-sm probabilities", "Consensus M0", "Dawid-Skene", "Likelihood ratio only")
GAP_PROBS = ("Ours", "SaT-12l-sm probabilities", "Masked LM (PuncEv)", "Likelihood ratio only")
CONTRASTS = ("SaT-12l-sm probabilities", "Consensus M0", "Likelihood ratio only")
KS = (0.05, 0.10, 0.20, 0.30)
COVERAGES = tuple(np.round(np.arange(1, 11) / 10, 1))
CONFIDENCES = ("Margin", "Entropy", "Entropy (contested)")
TARGETS = (0.8, 0.9)
TRANSFER = {"gum": ("gentle", "lines", "ewt", "ewtdev", "linesx"), "ewtdev": ("ewt",)}
E5_ROWS = ("Ours", "SaT-12l-sm probabilities", "SaT-12l-sm output as reference", "Consensus M0", "Dawid-Skene",
           "Likelihood ratio only", "Masked LM (PuncEv)")
COMBOS = {"Ours": ("Ours",), "Ours + entropy": ("Ours", "Entropy"),
          "Ours + all new": ("Ours", "Entropy", "Entropy (contested)", "Margin", "GPT-2 perplexity",
                             "Likelihood ratio only")}
LR_LAMBDA, COMBO_LAMBDA = 1e-6, 1e-3
LR_TRAIN = ROOT / "data/lm_cache/bert_probe_v1.1/raw/train.pt"
N_RANDOM = 200


# ------------------------------------------------------------------ metrics (unit-tested)
def binary_entropy(p: np.ndarray) -> np.ndarray:
    p = np.clip(np.asarray(p, float), 1e-12, 1 - 1e-12)
    return -(p * np.log2(p) + (1 - p) * np.log2(1 - p))


def doc_entropy(p: np.ndarray, mask: np.ndarray | None = None) -> float:
    """Mean binary entropy (bits) of the boundary probabilities, over all gaps or the masked ones; 0 if none."""
    h = binary_entropy(p)
    if mask is not None:
        h = h[np.asarray(mask, bool)]
    return float(h.mean()) if len(h) else 0.0


def contested(rows: np.ndarray) -> np.ndarray:
    """Gaps on which the candidate rows (m, n) do not all agree."""
    rows = np.asarray(rows, bool)
    return rows.any(0) & ~rows.all(0)


def margins(score: np.ndarray, n_sys: int = N_SYS) -> np.ndarray:
    """Per document: best minus second-best item score."""
    s = np.sort(tie_exact(score).reshape(-1, n_sys), axis=1)
    return s[:, -1] - s[:, -2]


def low_quality(f1: np.ndarray, bar: float | None = None) -> np.ndarray:
    """True F1 at or below the bar (default: the 25th percentile of these items)."""
    f1 = tie_exact(f1)
    return f1 <= (np.quantile(f1, 0.25) if bar is None else bar)


def spearman(a: np.ndarray, b: np.ndarray) -> float:
    """Tie-exact Spearman; undefined (NaN) if the reference is constant, 0 if only the score is constant."""
    a, b = tie_exact(a), tie_exact(b)
    if len(a) < 2 or np.all(b == b[0]):
        return float("nan")
    if np.all(a == a[0]):
        return 0.0
    return float(np.corrcoef(rankdata(a), rankdata(b))[0, 1])


def per_fold_spearman(score: np.ndarray, f1: np.ndarray, doc_fold: np.ndarray, n_sys: int = N_SYS) -> dict:
    """Spearman inside every fold with >= 2 documents and non-constant true F1 (a constant score counts as 0)."""
    item_fold = np.repeat(np.asarray(doc_fold), n_sys)
    out = {}
    for g in sorted(set(np.asarray(doc_fold).tolist())):
        idx = item_fold == g
        if (np.asarray(doc_fold) == g).sum() < 2 or np.all(tie_exact(f1[idx]) == tie_exact(f1[idx])[0]):
            continue
        out[g] = spearman(score[idx], f1[idx])
    return out


def flag_weights(score: np.ndarray, m: int) -> np.ndarray:
    """Expected 0/1 flags of the m lowest scores when ties at the cut are broken uniformly at random."""
    s = tie_exact(score)
    m = int(min(max(m, 0), len(s)))
    w = np.zeros(len(s))
    if m == 0:
        return w
    t = np.sort(s)[m - 1]
    below, tied = s < t, s == t
    w[below] = 1.0
    w[tied] = (m - below.sum()) / tied.sum()
    return w


def precision_recall_at(score: np.ndarray, low: np.ndarray, frac: float) -> tuple[float, float]:
    """Flag the lowest-scored frac of items as low quality: (precision, recall) against the label ``low``."""
    m = max(1, int(round(frac * len(score))))
    hit = float((flag_weights(score, m) * low).sum())
    return hit / m, (hit / low.sum() if low.sum() else float("nan"))


def auroc(bad: np.ndarray, label: np.ndarray) -> float:
    """P(score of a positive > score of a negative), ties 0.5 (Mann-Whitney); ``bad`` = higher means more likely positive."""
    label = np.asarray(label, bool)
    npos, nneg = int(label.sum()), int((~label).sum())
    if npos == 0 or nneg == 0:
        return float("nan")
    r = rankdata(tie_exact(bad))
    return float((r[label].sum() - npos * (npos + 1) / 2) / (npos * nneg))


def _threshold_counts(bad: np.ndarray, label: np.ndarray):
    s = tie_exact(bad)
    order = np.argsort(-s, kind="mergesort")
    s, lab = s[order], np.asarray(label, bool)[order]
    last = np.flatnonzero(np.r_[s[1:] != s[:-1], True])      # last position of every group of tied scores
    return np.cumsum(lab)[last], np.cumsum(~lab)[last]


def average_precision(bad: np.ndarray, label: np.ndarray) -> float:
    """Area under the precision-recall step curve; tied scores form one threshold (as sklearn)."""
    npos = int(np.sum(label))
    if npos == 0:
        return float("nan")
    tp, fp = _threshold_counts(bad, label)
    rec = tp / npos
    return float(np.sum((rec - np.r_[0.0, rec[:-1]]) * tp / (tp + fp)))


def roc_points(bad: np.ndarray, label: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    tp, fp = _threshold_counts(bad, label)
    return np.r_[0.0, fp / max(fp[-1], 1)], np.r_[0.0, tp / max(tp[-1], 1)]


def recall_threshold(score: np.ndarray, low: np.ndarray, target: float) -> float:
    """Smallest threshold t such that at least ``target`` of the low-quality items have score <= t."""
    s = np.sort(tie_exact(score)[np.asarray(low, bool)])
    return float(s[max(int(math.ceil(target * len(s))) - 1, 0)])


def review(score: np.ndarray, low: np.ndarray, tau: float) -> dict:
    flag = tie_exact(score) <= tau
    caught = float((flag & low).sum())
    return {"review_share": float(flag.mean()), "recall": caught / low.sum() if low.sum() else float("nan"),
            "precision": caught / flag.sum() if flag.sum() else float("nan"), "base_rate": float(low.mean())}


def doc_stats(score: np.ndarray, f1: np.ndarray, n_sys: int = N_SYS, sat: int = SAT_INDEX) -> dict:
    """Per document: pairwise credit sum and count (pairs with different true F1; score ties 0.5), expected top-1 hit,
    expected regret of the selected system, regret of Always-SaT, expected share 'selection not worse than SaT'."""
    s, g = tie_exact(score).reshape(-1, n_sys), tie_exact(f1).reshape(-1, n_sys)
    iu = np.triu_indices(n_sys, 1)
    ds, dg = s[:, iu[0]] - s[:, iu[1]], g[:, iu[0]] - g[:, iu[1]]
    valid = dg != 0
    cred = np.where(ds == 0, 0.5, (np.sign(ds) == np.sign(dg)).astype(float))
    top = s == s.max(1, keepdims=True)
    n_top = top.sum(1)
    best = g.max(1)
    return {"pair_sum": (cred * valid).sum(1), "pair_n": valid.sum(1).astype(float),
            "top1": (top & (g == best[:, None])).sum(1) / n_top, "regret": best - (g * top).sum(1) / n_top,
            "sat_regret": best - g[:, sat], "not_worse": ((g >= g[:, [sat]]) & top).sum(1) / n_top}


def confidence_order(conf: np.ndarray, seed: int = SEED) -> np.ndarray:
    """Documents from most to least confident; ties broken by a fixed random permutation."""
    tie = np.random.default_rng(seed).permutation(len(conf))
    return np.lexsort((tie, -tie_exact(conf)))


def risk_coverage(order: np.ndarray, st: dict, coverages=COVERAGES, score=None, f1=None, n_sys: int = N_SYS) -> dict:
    out = {k: [] for k in ("risk", "top1", "regret", "sat_regret", "not_worse", "spearman")}
    for c in coverages:
        kept = order[:max(1, int(math.ceil(c * len(order) - 1e-9)))]
        n = st["pair_n"][kept].sum()
        out["risk"].append(float(1 - st["pair_sum"][kept].sum() / n) if n else float("nan"))
        for k in ("top1", "regret", "sat_regret", "not_worse"):
            out[k].append(float(st[k][kept].mean()))
        if score is not None:
            rows = (kept[:, None] * n_sys + np.arange(n_sys)).ravel()
            out["spearman"].append(spearman(score[rows], f1[rows]))
    out["aurc"] = float(np.nanmean(out["risk"]))
    return out


def ece(prob: np.ndarray, outcome: np.ndarray, bins: int = 10) -> dict:
    """Equal-width reliability bins on [0, 1]: ECE, Brier, and per-bin (count, mean prob, mean outcome)."""
    prob, outcome = np.asarray(prob, float), np.asarray(outcome, float)
    b = np.clip(np.digitize(prob, np.linspace(0, 1, bins + 1)[1:-1]), 0, bins - 1)
    rows, total = [], 0.0
    for k in range(bins):
        sel = b == k
        if sel.any():
            mp, mo = float(prob[sel].mean()), float(outcome[sel].mean())
            total += sel.sum() / len(prob) * abs(mp - mo)
            rows.append([int(sel.sum()), mp, mo])
        else:
            rows.append([0, float("nan"), float("nan")])
    return {"ece": float(total), "brier": float(np.mean((prob - outcome) ** 2)), "bins": rows}


def item_calibration(score: np.ndarray, f1: np.ndarray, low: np.ndarray, bins: int = 10) -> dict:
    """Equal-mass bins of the score: mean score, mean true F1, low-quality rate; ECE = sum n_b/N |score - F1|."""
    s, f = tie_exact(score), tie_exact(f1)
    order = np.argsort(s, kind="mergesort")
    rows, total = [], 0.0
    for part in np.array_split(order, bins):
        if not len(part):
            continue
        ms, mf = float(s[part].mean()), float(f[part].mean())
        total += len(part) / len(s) * abs(ms - mf)
        rows.append([int(len(part)), ms, mf, float(np.mean(low[part]))])
    arr = np.array(rows)
    return {"ece": float(total), "monotonic_rho": spearman(arr[:, 1], arr[:, 2]),
            "low_rate_rho": spearman(arr[:, 1], -arr[:, 3]), "bins": rows}


def boot_ci(draws) -> list[float]:
    d = np.asarray(draws, float)
    d = d[np.isfinite(d)]
    return [float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5))] if len(d) else [float("nan")] * 2


def item_rows(idx: np.ndarray, n_sys: int = N_SYS) -> np.ndarray:
    return (np.asarray(idx)[:, None] * n_sys + np.arange(n_sys)).ravel()


# ------------------------------------------------------------------ stage: item scores
def lr_features(path: Path, docs) -> np.ndarray:
    import torch
    saved = torch.load(path, weights_only=False)
    if list(saved["doc_ids"]) != [d.doc_id for d in docs]:
        raise RuntimeError(f"likelihood-ratio features of {path} are not aligned with the corpus documents")
    return saved["lr"].numpy().astype(float)


def collect(args) -> None:
    from .a6_combine import FINAL
    from .a6_data import logo_folds, surfaces
    from .a6_signals import fit_logistic_np, predict_logistic_np
    from .a9_layout import NL
    from .a11_analysis import soft_f1_end
    from .a12_test import TEST
    from .a13_baselines import FEATURES, item_scores, load_corpus, make_scorers, priors_for, sat_platt
    from .a13b_classic import Perplexity, ds_fit, ds_item_scores, ppl_scorer

    ppl = Perplexity(args.threads)
    with FINAL.open("rb") as handle:
        final = pickle.load(handle)
    gum = load_corpus("gum")
    gum_fold = logo_folds(gum.docs)
    x_gum = lr_features(LR_TRAIN, gum.docs)
    y_gum = gum.y.astype(float)
    lr_all = fit_logistic_np(x_gum, y_gum, LR_LAMBDA)
    arrays: dict[str, np.ndarray] = {}
    for name in args.corpora:
        started = time.time()
        c = gum if name == "gum" else load_corpus(name)
        c.sat_p = sat_platt(gum, c, gum_fold)
        priors = priors_for(c, gum, final)
        if name == "gum":
            p_lr = np.zeros(len(y_gum))
            for g in sorted(set(gum_fold.tolist())):
                held = gum_fold == g
                p_lr[held] = predict_logistic_np(fit_logistic_np(x_gum[~held], y_gum[~held], LR_LAMBDA), x_gum[held])
        else:
            p_lr = predict_logistic_np(lr_all, lr_features(FEATURES[name], c.docs))
        offsets = [d.candidate_offsets for d in c.docs]
        arrays[f"{name}__genre"] = np.array([str(g) for g in c.genre])
        arrays[f"{name}__gaps"] = np.array([sl.stop - sl.start for sl in c.sl])
        arrays[f"{name}__y"] = c.y.astype(bool)
        arrays[f"{name}__par"] = np.asarray(c.par, bool)
        for key, value in (("SaT-12l-sm probabilities", c.sat_p), ("Masked LM (PuncEv)", c.puncev),
                           ("Likelihood ratio only", p_lr)):
            arrays[f"{name}__gap__{key}"] = np.asarray(value, float)
        for scen in c.scen:
            lay = scen == "nl"
            scorers = make_scorers(c, scen, priors)
            scores = item_scores(c, scen, scorers)
            cm = c.scen[scen]["cmat"]
            scores["Dawid-Skene"] = tie_exact(ds_item_scores(c, scen, ds_fit(c, scen)))
            texts = [d.text for d in (c.docs if not lay else surfaces(TEST["ewtdev-nl"] if name == "ewtdev" else NL[name]))]
            pscore = ppl_scorer(ppl, texts, offsets)
            scores["GPT-2 perplexity"] = tie_exact(np.concatenate([pscore(i, cm[:, sl]) for i, sl in enumerate(c.sl)]))
            q_lr = np.where(c.par, 1.0, p_lr) if lay else p_lr
            scores["Likelihood ratio only"] = tie_exact(np.concatenate([soft_f1_end(cm[:, sl], q_lr[sl]) for sl in c.sl]))
            ours_p = c.ev["final_layout" if lay else "final_flat"]
            h = np.array([doc_entropy(ours_p[sl]) for sl in c.sl])
            hc = np.array([doc_entropy(ours_p[sl], contested(cm[:, sl])) for sl in c.sl])
            scores["Entropy"] = tie_exact(np.repeat(-h, N_SYS))
            scores["Entropy (contested)"] = tie_exact(np.repeat(-hc, N_SYS))
            scores["Margin"] = tie_exact(np.repeat(margins(scores["Ours"]), N_SYS))
            for key in SIGNALS:
                arrays[f"{name}__{scen}__{key}"] = np.asarray(scores[key], float)
            arrays[f"{name}__{scen}__f1"] = np.asarray(c.scen[scen]["f1"], float)
            arrays[f"{name}__{scen}__gap__Ours"] = np.asarray(ours_p, float)
            print(json.dumps({"status": "A14_SCORES", "corpus": name, "scenario": scen,
                              "seconds": round(time.time() - started, 1)}), flush=True)
    RESULTS.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(SCORES, **arrays)
    print(json.dumps({"status": "A14_SCORES_SAVED", "path": str(SCORES)}), flush=True)


# ------------------------------------------------------------------ stage: analysis
class Data:
    def __init__(self, path: Path = SCORES):
        z = np.load(path, allow_pickle=False)
        self.z = {k: z[k] for k in z.files}

    def corpora(self):
        return [n for n in NAMES if f"{n}__genre" in self.z]

    def scenarios(self, name: str):
        return [s for s in ("flat", "nl") if f"{name}__{s}__f1" in self.z]

    def item(self, name: str, scen: str, key: str) -> np.ndarray:
        return self.z[f"{name}__{scen}__{key}"]

    def genre(self, name: str) -> np.ndarray:
        return self.z[f"{name}__genre"]


def integrity(d: Data) -> dict:
    """Recomputed global Spearman of ours and B1-B9 against results/a13/classic.json."""
    from .a9_layout import fast_stats
    classic = json.loads((ROOT / "results/a13/classic.json").read_text())["corpora"]
    out, worst_ours = {}, 0.0
    for name in d.corpora():
        for scen in d.scenarios(name):
            table = classic.get(name, {}).get("scenarios", {}).get(scen, {}).get("table", {})
            f1 = d.item(name, scen, "f1")
            diffs = {}
            for key in ("Ours",) + BASELINES:
                if key in table:
                    rho = float(fast_stats(np.array([d.item(name, scen, key)]), f1)[0, 0])
                    diffs[key] = abs(rho - table[key]["global_spearman"][0])
            worst_ours = max(worst_ours, diffs.get("Ours", 0.0))
            out[f"{name}/{scen}"] = diffs
    if worst_ours > 1e-9:
        raise RuntimeError(f"Ours does not reproduce amendment 13 (max |diff| {worst_ours:.2e})")
    return {"max_abs_diff": {k: max((v.get(k, 0.0) for v in out.values()), default=0.0) for k in ("Ours",) + BASELINES},
            "per_cell": out}


def analyze_cell(d: Data, name: str, scen: str, n_boot: int, curves: dict) -> dict:
    from .a8_supplement import resample_plan
    f1 = d.item(name, scen, "f1")
    genre = d.genre(name)
    low = low_quality(f1)
    scores = {k: d.item(name, scen, k) for k in SIGNALS}
    rng = np.random.default_rng(SEED)
    randoms = [rng.random(len(f1)) for _ in range(N_RANDOM)]
    cell = {"n_items": int(len(f1)), "n_docs": int(len(genre)), "low_bar": float(np.quantile(tie_exact(f1), 0.25)),
            "base_rate": float(low.mean())}

    # E1 per-fold Spearman
    e1 = {}
    for k, v in scores.items():
        folds = per_fold_spearman(v, f1, genre)
        vals = np.array(list(folds.values()), float)
        e1[k] = {"folds": folds, "mean": float(np.mean(vals)) if len(vals) else float("nan"),
                 "sd": float(np.std(vals, ddof=1)) if len(vals) > 1 else float("nan"), "pooled": spearman(v, f1)}
    rf = [np.array(list(per_fold_spearman(r, f1, genre).values()), float) for r in randoms]
    e1["Random"] = {"mean": float(np.mean([x.mean() for x in rf])) if len(rf[0]) else float("nan"),
                    "sd": float(np.mean([x.std(ddof=1) for x in rf])) if len(rf[0]) > 1 else float("nan"),
                    "pooled": float(np.mean([spearman(r, f1) for r in randoms])), "n_folds": int(len(rf[0]))}
    cell["e1"] = e1

    # E2 + E3 point estimates and bootstrap
    def point(v, lab):
        pr = [precision_recall_at(v, lab, k) for k in KS]
        return [auroc(-v, lab), average_precision(-v, lab)] + [p for p, _ in pr] + [r for _, r in pr]

    names = list(scores)
    pt = {k: point(scores[k], low) for k in names}
    plan = resample_plan(genre, n_boot)
    draws = np.array([[point(scores[k][item_rows(idx)], low[item_rows(idx)]) for k in names]
                      for idx in plan])                                   # (B, signals, metrics)
    metric_names = ["auroc", "auprc"] + [f"p@{int(k * 100)}" for k in KS] + [f"r@{int(k * 100)}" for k in KS]
    e23 = {}
    for i, k in enumerate(names):
        e23[k] = {m: [float(pt[k][j]), *boot_ci(draws[:, i, j])] for j, m in enumerate(metric_names)}
    e23["Random"] = {"auroc": [0.5], "auprc": [float(low.mean())],
                     **{f"p@{int(k * 100)}": [float(low.mean())] for k in KS},
                     **{f"r@{int(k * 100)}": [float(max(1, round(k * len(f1))) / len(f1))] for k in KS}}
    io = names.index("Ours")
    e23["_ours_minus"] = {b: {m: [float(pt["Ours"][j] - pt[b][j]), *boot_ci(draws[:, io, j] - draws[:, names.index(b), j])]
                              for j, m in enumerate(metric_names[:2])} for b in CONTRASTS + ("Entropy",)}
    cell["e23"] = e23
    for k in names:
        fpr, tpr = roc_points(-scores[k], low)
        curves[f"{name}__{scen}__roc__{k}"] = np.vstack([fpr, tpr])

    # E4 risk-coverage of selection with our score
    st = doc_stats(scores["Ours"], f1)
    conf = {"Margin": margins(scores["Ours"]), "Entropy": scores["Entropy"][::N_SYS],
            "Entropy (contested)": scores["Entropy (contested)"][::N_SYS]}
    e4 = {k: risk_coverage(confidence_order(v), st, score=scores["Ours"], f1=f1) for k, v in conf.items()}
    rand = [risk_coverage(np.random.default_rng(SEED + r).permutation(len(genre)), st) for r in range(N_RANDOM)]
    e4["Random"] = {m: list(np.nanmean([x[m] for x in rand], 0)) for m in ("risk", "top1", "regret", "sat_regret", "not_worse")}
    e4["Random"]["aurc"] = float(np.mean([x["aurc"] for x in rand]))
    full_risk = e4["Margin"]["risk"][-1]
    for k, v in conf.items():
        bd = []
        for idx in plan:
            sub = {m: a[idx] for m, a in st.items()}
            rc = risk_coverage(confidence_order(v[idx]), sub)
            bd.append(rc["aurc"] - rc["risk"][-1])
        e4[k]["aurc_minus_full"] = [float(e4[k]["aurc"] - full_risk), *boot_ci(bd)]
        curves[f"{name}__{scen}__rc__{k}"] = np.array(e4[k]["risk"])
    curves[f"{name}__{scen}__rc__Random"] = np.array(e4["Random"]["risk"])
    cell["e4"] = e4

    # E6 calibration (item level)
    cell["e6_items"] = {k: item_calibration(scores[k], f1, low) for k in F1_SCALE}
    return cell


def gap_calibration(d: Data) -> dict:
    out = {}
    for name in d.corpora():
        y = d.z[f"{name}__y"]
        row = {}
        for key in GAP_PROBS:
            p = d.z[f"{name}__flat__gap__Ours"] if key == "Ours" else d.z[f"{name}__gap__{key}"]
            row[key] = ece(p, y)
        if f"{name}__nl__gap__Ours" in d.z:
            row["Ours (layout)"] = ece(d.z[f"{name}__nl__gap__Ours"], y)
        out[name] = row
    return out


def transfer(d: Data) -> dict:
    """E5: quality bar and review threshold fixed on a development corpus, applied to the test corpora."""
    out = {}
    for dev, tests in TRANSFER.items():
        for scen in ("flat", "nl"):
            if scen not in d.scenarios(dev):
                continue
            f1d = d.item(dev, scen, "f1")
            bar = float(np.quantile(tie_exact(f1d), 0.25))
            lowd = low_quality(f1d, bar)
            block = {"bar": bar, "dev_base_rate": float(lowd.mean()), "tests": {}}
            for target in TARGETS:
                taus = {k: recall_threshold(d.item(dev, scen, k), lowd, target) for k in E5_ROWS}
                block[f"tau@{target}"] = taus
                block[f"dev@{target}"] = {k: review(d.item(dev, scen, k), lowd, taus[k]) for k in E5_ROWS}
                for t in tests:
                    if scen not in d.scenarios(t):
                        continue
                    f1t = d.item(t, scen, "f1")
                    lowt = low_quality(f1t, bar)
                    block["tests"].setdefault(t, {})[f"{target}"] = {k: review(d.item(t, scen, k), lowt, taus[k]) for k in E5_ROWS}
            out[f"{dev}/{scen}"] = block
    return out


def complementarity(d: Data, n_boot: int) -> dict:
    """E8: correlation of every new signal with ours; logistic combinations fitted on the development corpus."""
    from .a6_signals import fit_logistic_np, predict_logistic_np
    from .a8_supplement import resample_plan
    out = {"rho_with_ours": {}, "combos": {}}
    for name in d.corpora():
        for scen in d.scenarios(name):
            ours = d.item(name, scen, "Ours")
            out["rho_with_ours"][f"{name}/{scen}"] = {k: spearman(d.item(name, scen, k), ours)
                                                      for k in NEW + ("GPT-2 perplexity", "SaT-12l-sm probabilities")}
    for dev, tests in TRANSFER.items():
        for scen in ("flat", "nl"):
            if scen not in d.scenarios(dev):
                continue
            lowd = low_quality(d.item(dev, scen, "f1"))
            models = {c: fit_logistic_np(np.column_stack([d.item(dev, scen, k) for k in feats]), lowd.astype(float), COMBO_LAMBDA)
                      for c, feats in COMBOS.items()}
            block = {"weights": {c: [float(w) for w in m["w"]] for c, m in models.items()}, "tests": {}}
            for t in tests:
                if scen not in d.scenarios(t):
                    continue
                lowt = low_quality(d.item(t, scen, "f1"))
                prob = {c: predict_logistic_np(models[c], np.column_stack([d.item(t, scen, k) for k in COMBOS[c]]))
                        for c in COMBOS}
                plan = resample_plan(d.genre(t), n_boot)
                res = {}
                for c in COMBOS:
                    pt = [auroc(prob[c], lowt), average_precision(prob[c], lowt)]
                    dr = []
                    for idx in plan:
                        r = item_rows(idx)
                        dr.append([auroc(prob[c][r], lowt[r]) - auroc(prob["Ours"][r], lowt[r]),
                                   average_precision(prob[c][r], lowt[r]) - average_precision(prob["Ours"][r], lowt[r])])
                    dr = np.array(dr)
                    res[c] = {"auroc": pt[0], "auprc": pt[1],
                              "minus_ours_auroc": [pt[0] - auroc(prob["Ours"], lowt), *boot_ci(dr[:, 0])],
                              "minus_ours_auprc": [pt[1] - average_precision(prob["Ours"], lowt), *boot_ci(dr[:, 1])]}
                block["tests"][t] = res
            out["combos"][f"{dev}/{scen}"] = block
    return out


def analyze(args) -> None:
    d = Data()
    report = {"note": "amendment 14 (post-hoc, P): the score as a quality-estimation signal; see PREREGISTRATION",
              "integrity": integrity(d), "corpora": {}}
    print(json.dumps({"status": "A14_INTEGRITY", "max_abs_diff": report["integrity"]["max_abs_diff"]}), flush=True)
    curves: dict[str, np.ndarray] = {}
    for name in d.corpora():
        report["corpora"][name] = {}
        for scen in d.scenarios(name):
            started = time.time()
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", RuntimeWarning)
                report["corpora"][name][scen] = analyze_cell(d, name, scen, args.bootstrap, curves)
            print(json.dumps({"status": "A14_CELL", "corpus": name, "scenario": scen,
                              "seconds": round(time.time() - started, 1)}), flush=True)
    report["e6_gaps"] = gap_calibration(d)
    report["e5"] = transfer(d)
    report["e8"] = complementarity(d, args.bootstrap)
    RESULTS.mkdir(parents=True, exist_ok=True)
    (RESULTS / "report.json").write_text(json.dumps(report, ensure_ascii=False, indent=1, default=_json) + "\n")
    np.savez_compressed(RESULTS / "curves.npz", **curves)
    (RESULTS / "summary.md").write_text(summary(report))
    print(json.dumps({"status": "A14_COMPLETE"}), flush=True)


def _json(x):
    if isinstance(x, (np.integer,)):
        return int(x)
    if isinstance(x, (np.floating,)):
        return float(x)
    if isinstance(x, np.ndarray):
        return x.tolist()
    raise TypeError(type(x))


# ------------------------------------------------------------------ summary (Chinese, like the other result files)
SHORT = {"Ours": "我们", "Punctuation rule": "B1 规则", "Length prior": "B2 句长", "Masked LM (PuncEv)": "B3 遮蔽 LM",
         "SaT-12l-sm output as reference": "B4 SaT 切分", "SaT-12l-sm probabilities": "B5 SaT 概率", "Consensus M0": "B6 共识",
         "DocAgree": "B7 DocAgree", "GPT-2 perplexity": "B8 GPT-2", "Dawid-Skene": "B9 DS", "Likelihood ratio only": "LR-only",
         "Entropy": "−熵", "Entropy (contested)": "−熵（争议）", "Margin": "margin", "Random": "随机"}


def _f(x, d=3, sign=False) -> str:
    if x is None or (isinstance(x, float) and not math.isfinite(x)):
        return "–"
    return f"{x:+.{d}f}" if sign else f"{x:.{d}f}"


def _ci(v, d=3, sign=False) -> str:
    return f"{_f(v[0], d, sign)} [{_f(v[1], d, sign)}, {_f(v[2], d, sign)}]" if len(v) == 3 else _f(v[0], d, sign)


def summary(r: dict) -> str:
    L = ["# 修订 14：把分数当作质量估计信号（事后分析 P）", "",
         "低质量 = 真实 F1 处在该语料条目的最低 25%（并列计入）。所有信号越高 = 预测质量越好；E2/E3 用负的分数找低质量。",
         "LR-only = 只用 BERT 插入似然比特征的证据 + Q̃_end；熵、margin 为文档级（同一文档四个条目相同）。", "",
         "完整性核对（重算 vs 修订 13 classic.json 的全局 Spearman，最大绝对差）：" +
         "，".join(f"{SHORT[k]} {v:.1e}" for k, v in r["integrity"]["max_abs_diff"].items()), ""]
    for scen in ("flat", "nl"):
        cells = [(n, r["corpora"][n][scen]) for n in r["corpora"] if scen in r["corpora"][n]]
        if not cells:
            continue
        tag = "无换行" if scen == "flat" else "带版式"
        L += [f"## {tag}", "", "低质量线（第 25 百分位 F1）/ 比例：" +
              "；".join(f"{LABEL[n]} {c['low_bar']:.3f} / {c['base_rate']:.2f}" for n, c in cells), ""]
        L += [f"### E1 每折 Spearman（均值 ± 标准差；括号内为合并的全局值）", "",
              "| 信号 | " + " | ".join(LABEL[n] for n, _ in cells) + " |", "|---|" + "---:|" * len(cells)]
        for k in SIGNALS + ("Random",):
            L.append(f"| {SHORT[k]} | " + " | ".join(f"{_f(c['e1'][k]['mean'], 2)} ± {_f(c['e1'][k]['sd'], 2)} ({_f(c['e1'][k]['pooled'], 2)})"
                                                     for _, c in cells) + " |")
        L += ["", "### E3 AUROC / AUPRC（找出低质量条目）", "", "| 信号 | " + " | ".join(LABEL[n] for n, _ in cells) + " |",
              "|---|" + "---:|" * len(cells)]
        for k in SIGNALS + ("Random",):
            L.append(f"| {SHORT[k]} | " + " | ".join(f"{_f(c['e23'][k]['auroc'][0])} / {_f(c['e23'][k]['auprc'][0])}" for _, c in cells) + " |")
        L += ["", "我们 − 对照（AUROC，95% CI）：" + "；".join(
            f"{LABEL[n]}: " + "，".join(f"{SHORT[b]} {_ci(v['auroc'], sign=True)}" for b, v in c["e23"]["_ours_minus"].items())
            for n, c in cells), ""]
        L += ["### E2 bottom-k：precision@k / recall@k（k = 5, 10, 20, 30%）", ""]
        for n, c in cells:
            L += [f"**{LABEL[n]}**（低质量比例 {c['base_rate']:.2f}）", "", "| 信号 | " + " | ".join(f"k={int(k * 100)}%" for k in KS) + " |",
                  "|---|" + "---:|" * len(KS)]
            for k in SIGNALS + ("Random",):
                L.append(f"| {SHORT[k]} | " + " | ".join(f"{_f(c['e23'][k][f'p@{int(x * 100)}'][0], 2)} / {_f(c['e23'][k][f'r@{int(x * 100)}'][0], 2)}"
                                                         for x in KS) + " |")
            L.append("")
        L += ["### E4 risk–coverage（按置信度保留文档，在保留部分上用我们的分数）", "",
              "风险 = 1 − 文档内配对准确率；AURC = 10 个覆盖率上风险的平均（越低越好）；最后一列为 AURC − 全覆盖风险 [95% CI]。", "",
              "| 语料 | 置信度 | 风险@20% | 风险@50% | 风险@100% | AURC | 相对全覆盖 | top-1@50% | 遗憾@50%（Always-SaT） |",
              "|---|---|---:|---:|---:|---:|---:|---:|---:|"]
        for n, c in cells:
            for k in CONFIDENCES + ("Random",):
                e = c["e4"][k]
                L.append(f"| {LABEL[n]} | {SHORT[k]} | {_f(e['risk'][1])} | {_f(e['risk'][4])} | {_f(e['risk'][9])} | {_f(e['aurc'])} | "
                         f"{_ci(e['aurc_minus_full'], sign=True) if 'aurc_minus_full' in e else '–'} | {_f(e['top1'][4], 2)} | "
                         f"{_f(e['regret'][4], 4)}（{_f(e['sat_regret'][4], 4)}） |")
        L += ["", "### E6 条目级校准（10 个等量区间；ECE = Σ n_b/N |平均分数 − 平均真实 F1|；单调性 = 区间均值的 Spearman）", "",
              "| 信号 | " + " | ".join(LABEL[n] for n, _ in cells) + " |", "|---|" + "---:|" * len(cells)]
        for k in F1_SCALE:
            L.append(f"| {SHORT[k]} | " + " | ".join(f"{_f(c['e6_items'][k]['ece'])} ({_f(c['e6_items'][k]['monotonic_rho'], 2)})"
                                                     for _, c in cells) + " |")
        L.append("")
    L += ["## E5 人工审阅阈值（在开发语料上定质量线与阈值，固定后用到测试语料）", ""]
    for key, b in r["e5"].items():
        dev, scen = key.split("/")
        L += [f"**开发 = {LABEL[dev]}（{'无换行' if scen == 'flat' else '带版式'}）**：质量线 F1 ≤ {b['bar']:.3f}（开发语料低质量比例 {b['dev_base_rate']:.2f}）", "",
              "| 测试语料 | 目标召回 | 信号 | 送审比例 | 召回率 | 精确率 | 低质量比例 |", "|---|---:|---|---:|---:|---:|---:|"]
        for t, res in b["tests"].items():
            for target, rows in res.items():
                for k, v in rows.items():
                    L.append(f"| {LABEL[t]} | {target} | {SHORT[k]} | {_f(v['review_share'], 2)} | {_f(v['recall'], 2)} | "
                             f"{_f(v['precision'], 2)} | {_f(v['base_rate'], 2)} |")
        L.append("")
    L += ["## E6 空隙级校准（无换行；10 个等宽区间）", "", "| 语料 | 概率 | ECE | Brier |", "|---|---|---:|---:|"]
    for n, row in r["e6_gaps"].items():
        for k, v in row.items():
            L.append(f"| {LABEL[n]} | {SHORT.get(k, k)} | {v['ece']:.4f} | {v['brier']:.4f} |")
    L += ["", "## E8 互补性", "", "与我们的分数在条目上的 Spearman：", ""]
    for key, row in r["e8"]["rho_with_ours"].items():
        n, scen = key.split("/")
        L.append(f"- {LABEL[n]}（{scen}）：" + "，".join(f"{SHORT[k]} {_f(v, 2)}" for k, v in row.items()))
    L += ["", "logistic 组合（开发语料拟合，测试语料评估；组合 − 我们单独，95% CI）：", ""]
    for key, b in r["e8"]["combos"].items():
        dev, scen = key.split("/")
        for t, res in b["tests"].items():
            L.append(f"- {LABEL[dev]} → {LABEL[t]}（{scen}）：" + "；".join(
                f"{c} AUROC {_f(v['auroc'])} ({_ci(v['minus_ours_auroc'], sign=True)}), AUPRC {_f(v['auprc'])} ({_ci(v['minus_ours_auprc'], sign=True)})"
                for c, v in res.items() if c != "Ours"))
    return "\n".join(L) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--stage", choices=("scores", "analyze", "all"), default="all")
    parser.add_argument("--corpora", nargs="*", default=list(NAMES))
    parser.add_argument("--bootstrap", type=int, default=1000)
    parser.add_argument("--threads", type=int, default=16)
    args = parser.parse_args()
    if args.stage in ("scores", "all"):
        collect(args)
    if args.stage in ("analyze", "all"):
        analyze(args)


if __name__ == "__main__":
    main()
