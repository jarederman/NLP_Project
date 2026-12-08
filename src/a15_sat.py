"""Amendment 15 (post-hoc, P; no decisions): how much of the final evaluator is SaT? Source ablations of the fusion
and same-family bias (PREREGISTRATION amendment 15).

  fit      CPU  refit the frozen fusion recipe (amendments 10/11, B-qb: BCE warm start, then quality + BCE objective;
                GUM leave-one-genre-out for GUM, all of GUM train for every other corpus) with evidence sources removed
                -> results/a15/{evidence.npz, fit.json}; the full design must reproduce the frozen evaluator
  analyze  CPU  per variant: V1 global Spearman and within-document pairwise accuracy (all outputs, without SaT-3l-sm,
                without the SaT family), V4 AUROC, paired bootstrap contrasts; family bias: rank residual and undeserved
                within-document wins per segmenter, error sharing and endorsement of each segmenter's exclusive errors
                -> results/a15/{report.json, summary.md}

    python -m src.a15_sat --stage all --bootstrap 1000 --threads 16 --workers 8 [--resume]

Design-matrix columns (amendment 9/10): 0 probe, 1 SaT-12l logit, 2 ModernBERT logit, 24 rules, 4 n-gram features
[, paragraph flag]. Systems: SYSTEMS = (punkt, sat = SaT-3l-sm, stanza, wtp = WtP-bert-mini); SaT and WtP come from
the same group and lineage, so {sat, wtp} is the "SaT family" of the candidates.
"""

from __future__ import annotations

import argparse
import json
import pickle
import time
from dataclasses import replace
from pathlib import Path

import numpy as np
from scipy.stats import rankdata

from .quality_agreement import tie_exact

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results/a15"
EVIDENCE = RESULTS / "evidence.npz"
FIT = RESULTS / "fit.json"
N_SYS = 4
SYS = ("punkt", "sat", "stanza", "wtp")
SAT, WTP = 1, 3
OUTSIDE = (0, 2)                               # punkt, stanza: no shared lineage with SaT
NAMES = ("gum", "gentle", "lines", "ewt", "ewtdev", "linesx")
LAYOUT = ("gum", "gentle", "ewt", "ewtdev")    # corpora with a paragraphs-given condition
SETTING = {"flat": "T2", "nl": "T3"}
SOURCES = ("probe", "sat", "mb", "rules", "ngram")
VARIANTS = {"Full": SOURCES,
            "-SaT": ("probe", "mb", "rules", "ngram"),
            "-ModernBERT": ("probe", "sat", "rules", "ngram"),
            "-SaT -ModernBERT": ("probe", "rules", "ngram"),
            "-Probe": ("sat", "mb", "rules", "ngram"),
            "-Rules": ("probe", "sat", "mb", "ngram"),
            "-n-gram": ("probe", "sat", "mb", "rules"),
            "SaT + ModernBERT only": ("sat", "mb"),
            "SaT only": ("sat",)}
SAT12 = "SaT-12l probabilities"
B5 = "B5 SaT-12l-sm probabilities"
B6 = "B6 consensus"
EVALS = tuple(VARIANTS) + (SAT12, B5, B6)
GAP_EVIDENCE = (SAT12, B5, "Full", "-SaT", "-SaT -ModernBERT")
CONTRASTS = (("Full", "-SaT"), ("-SaT", B5), ("-SaT -ModernBERT", B5), ("Full", B5), ("Full", "SaT + ModernBERT only"),
             ("Full", "-SaT -ModernBERT"), ("SaT only", SAT12), ("-SaT", B6))
SUBSETS = {"all": (0, 1, 2, 3), "no SaT-3l-sm": (0, 2, 3), "no SaT family": (0, 2)}
TOL_FIT = 1e-6


# ------------------------------------------------------------------ pure helpers (unit-tested)
def column_groups(n_cols: int, layout: bool) -> dict:
    from .a6_signals import NGRAM_NAMES, RULE_NAMES
    r, g = len(RULE_NAMES), len(NGRAM_NAMES)
    groups = {"probe": [0], "sat": [1], "mb": [2], "rules": list(range(3, 3 + r)), "ngram": list(range(3 + r, 3 + r + g))}
    if layout:
        groups["par"] = [3 + r + g]
    if sum(len(v) for v in groups.values()) != n_cols:
        raise ValueError(f"design matrix has {n_cols} columns, expected {sum(len(v) for v in groups.values())}")
    return groups


def keep_columns(variant: str, n_cols: int, layout: bool) -> list[int]:
    """Columns of a variant; the layout evaluator always keeps its paragraph flag."""
    groups = column_groups(n_cols, layout)
    return sorted([c for s in VARIANTS[variant] for c in groups[s]] + groups.get("par", []))


def subset_rows(n_docs: int, keep, n_sys: int = N_SYS) -> np.ndarray:
    """Item rows (document-major) of the systems ``keep`` in every document."""
    return (np.arange(n_docs)[:, None] * n_sys + np.asarray(keep)[None, :]).ravel()


def block_rows(idx: np.ndarray, k: int) -> np.ndarray:
    return (np.asarray(idx)[:, None] * k + np.arange(k)).ravel()


def rank_residual(score: np.ndarray, f1: np.ndarray, n_sys: int = N_SYS) -> np.ndarray:
    """Mean percentile-rank residual per system (amendment 13 definition; > 0 = overrated)."""
    n = len(score)
    res = rankdata(tie_exact(score)) / n - rankdata(tie_exact(f1)) / n
    return res.reshape(-1, n_sys).mean(0)


def undeserved(score: np.ndarray, f1: np.ndarray, n_sys: int = N_SYS) -> tuple[np.ndarray, np.ndarray]:
    """Per document and system: (wins, pairs) over the within-document pairs in which the system is truly worse;
    a win = the evaluator scores it higher (ties 0.5)."""
    f = tie_exact(f1).reshape(-1, n_sys)
    s = tie_exact(score).reshape(-1, n_sys)
    worse = f[:, :, None] < f[:, None, :]
    win = (s[:, :, None] > s[:, None, :]) + 0.5 * (s[:, :, None] == s[:, None, :])
    return (worse * win).sum(2), worse.sum(2).astype(float)


def gap_errors(cmat: np.ndarray, y: np.ndarray) -> np.ndarray:
    """(systems, gaps) bool: the system's decision at the gap differs from gold."""
    return np.asarray(cmat, bool) != np.asarray(y, bool)[None, :]


def error_sharing(p: np.ndarray, cmat: np.ndarray, y: np.ndarray) -> dict:
    """Evidence thresholded at 0.5: for every system, the share of its gap errors that the evidence makes too
    (both are binary decisions at a gap, so erring together means making the same mistake), and the system's error count."""
    err = gap_errors(cmat, y)
    em = (np.asarray(p) > 0.5) != np.asarray(y, bool)
    out = {s: {"shared": float((err[k] & em).sum() / err[k].sum()) if err[k].sum() else float("nan"),
               "errors": int(err[k].sum())} for k, s in enumerate(SYS)}
    out["_evidence_errors"] = int(em.sum())
    return out


def exclusive_endorsement(p: np.ndarray, cmat: np.ndarray, y: np.ndarray, doc_of_gap: np.ndarray, n_docs: int):
    """Per document and system: (sum of endorsement, count) over the gaps at which only that system errs.
    Endorsement = the evidence's probability mass on the erring system's side (p for a false split, 1 - p for a miss)."""
    cmat = np.asarray(cmat, bool)
    err = gap_errors(cmat, y)
    only = err & (err.sum(0) == 1)[None, :]
    e = np.where(cmat, p[None, :], 1 - p[None, :])
    sums, counts = np.zeros((n_docs, len(cmat))), np.zeros((n_docs, len(cmat)))
    for k in range(len(cmat)):
        np.add.at(sums[:, k], doc_of_gap[only[k]], e[k, only[k]])
        np.add.at(counts[:, k], doc_of_gap[only[k]], 1.0)
    return sums, counts


def did(delta: np.ndarray, target: int) -> float:
    """Difference in differences: change for the target system minus the mean change for Punkt and Stanza."""
    return float(delta[target] - np.mean([delta[k] for k in OUTSIDE]))


def boot_ci(draws) -> list[float]:
    d = np.asarray(draws, float)
    d = d[np.isfinite(d)]
    return [float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5))] if len(d) else [float("nan")] * 2


def with_ci(point, draws) -> list[float]:
    return [float(point), *boot_ci(draws)]


# ------------------------------------------------------------------ stage: refit the fusion without sources
PARTS = RESULTS / "parts"
_W: dict = {}


def _slug(scen: str, variant: str) -> str:
    return f"{scen}__" + variant.replace(" ", "_").replace("+", "plus").replace("-", "minus")


def _init_worker(data: dict, threads: int) -> None:
    import torch
    torch.set_num_threads(threads)
    _W.update(data=data, torch=torch)


def _variant_job(task: tuple[str, str]) -> tuple[str, str, dict, dict, float]:
    """One (scenario, variant): GUM leave-one-genre-out evidence and the all-GUM model applied to every other corpus.
    The result is checkpointed under results/a15/parts/."""
    from .a10_quality import B_VARIANTS, prob
    from .a11_analysis import _final_quality, _fold_quality
    scen, v = task
    torch = _W["torch"]
    gum, xs, with_gum = _W["data"][scen]
    t0 = time.time()
    cols = keep_columns(v, gum.x.shape[1], scen == "nl")
    sub = replace(gum, x=gum.x[:, cols])
    weights = B_VARIANTS["B-qb"]
    out = {}
    if with_gum:
        out[f"gum__{scen}__{v}"] = _fold_quality(torch, sub, weights)
    model, theta = _final_quality(torch, sub, weights)
    for name, x in xs.items():
        out[f"{name}__{scen}__{v}"] = prob(model, theta, x[:, cols])
    co = {"columns": cols, "standardized_theta": [float(a) for a in theta[:-1]], "bias": float(theta[-1])}
    seconds = round(time.time() - t0, 1)
    np.savez_compressed(PARTS / f"{_slug(scen, v)}.npz", **out)
    (PARTS / f"{_slug(scen, v)}.json").write_text(json.dumps({"coefficients": co, "seconds": seconds}) + "\n")
    return scen, v, out, co, seconds


def fit(args) -> None:
    import multiprocessing as mp
    import shutil
    from .a6_combine import FINAL, PLATT_LAMBDA, dev_evidence
    from .a6_data import CORPORA, gold_sets, surfaces
    from .a6_signals import fit_logistic_np, predict_logistic_np
    from .a10_quality import SETTINGS, load
    from .a11_analysis import CACHE as A11_CACHE
    from .a12_test import TEST, design_for

    started = time.time()
    if PARTS.exists() and not args.resume:
        shutil.rmtree(PARTS)
    PARTS.mkdir(parents=True, exist_ok=True)
    gum_docs = surfaces(CORPORA["gum"])
    ev_gum, extras = dev_evidence(CORPORA["gum"], gum_docs, gold_sets(CORPORA["gum"]))
    with FINAL.open("rb") as handle:
        final = pickle.load(handle)
    ctx = {"ev_gum": ev_gum, "extras": extras, "final": final}
    arrays, info = {}, {"integrity_max_abs_diff": {}, "coefficients": {}, "seconds": {}}
    data, names_of = {}, {}
    for scen, t in SETTING.items():
        lay = scen == "nl"
        names = [n for n in args.corpora if not lay or n in LAYOUT]
        names_of[scen] = names
        gum = load("gum", SETTINGS[t], ctx)
        xs = {n: (design_for(n, t, surfaces(TEST[n]), final) if n in TEST else load(n, SETTINGS[t], ctx).x)
              for n in names if n != "gum"}
        data[scen] = (gum, xs, "gum" in names)
        # SaT-12l alone, Platt-calibrated on GUM (the SaT model inside our evidence)
        z = gum.x[:, [1]]
        if "gum" in names:
            p = np.zeros(len(gum.y))
            for g in sorted(set(gum.fold.tolist())):
                held = gum.fold == g
                p[held] = predict_logistic_np(fit_logistic_np(z[~held], gum.y[~held], PLATT_LAMBDA), z[held])
            arrays[f"gum__{scen}__{SAT12}"] = p
        platt = fit_logistic_np(z, gum.y, PLATT_LAMBDA)
        for name, x in xs.items():
            arrays[f"{name}__{scen}__{SAT12}"] = predict_logistic_np(platt, x[:, [1]])
        print(json.dumps({"status": "A15_LOADED", "scenario": scen, "seconds": round(time.time() - started, 1)}), flush=True)
    tasks = []
    for scen in SETTING:
        for v in VARIANTS:
            part = PARTS / f"{_slug(scen, v)}.npz"
            if part.exists():                                    # --resume: finished before an interruption
                with np.load(part) as z:
                    arrays.update({k: z[k] for k in z.files})
                meta = json.loads(part.with_suffix(".json").read_text())
                info["coefficients"][f"{scen}/{v}"], info["seconds"][f"{scen}/{v}"] = meta["coefficients"], meta["seconds"]
                print(json.dumps({"status": "A15_VARIANT_RESUMED", "scenario": scen, "variant": v}), flush=True)
            else:
                tasks.append((scen, v))
    threads = max(1, args.threads // args.workers)
    with mp.get_context("spawn").Pool(args.workers, initializer=_init_worker, initargs=(data, threads)) as pool:
        for scen, v, out, co, seconds in pool.imap_unordered(_variant_job, tasks):
            arrays.update(out)
            info["coefficients"][f"{scen}/{v}"], info["seconds"][f"{scen}/{v}"] = co, seconds
            print(json.dumps({"status": "A15_VARIANT", "scenario": scen, "variant": v, "columns": len(co["columns"]),
                              "seconds": seconds, "elapsed": round(time.time() - started, 1)}), flush=True)
    for scen in SETTING:
        key = "layout" if scen == "nl" else "flat"
        for name in names_of[scen]:
            frozen = (np.load(TEST[name].path("evidence_frozen.npz"))[f"final ({key})"] if name in TEST
                      else np.load(A11_CACHE / f"{name}.npz")[f"ev__final_{key}"])
            info["integrity_max_abs_diff"][f"{name}/{scen}"] = float(np.max(np.abs(arrays[f"{name}__{scen}__Full"] - frozen)))
    np.savez_compressed(EVIDENCE, **arrays)
    info["total_seconds"] = round(time.time() - started, 1)
    info["workers"], info["threads_per_worker"] = args.workers, threads
    FIT.write_text(json.dumps(info, indent=2) + "\n")
    worst = max(info["integrity_max_abs_diff"].values())
    print(json.dumps({"status": "A15_FIT_DONE", "integrity_worst": worst, "seconds": info["total_seconds"]}), flush=True)
    if worst > TOL_FIT:
        raise RuntimeError(f"The full refit does not reproduce the frozen evaluator (max |diff| {worst:.2e})")


# ------------------------------------------------------------------ stage: analysis
def item_scores(c, cm: np.ndarray, gap: dict) -> dict:
    from .a11_analysis import soft_f1_end
    return {k: tie_exact(np.concatenate([soft_f1_end(cm[:, sl], p[sl]) for sl in c.sl])) for k, p in gap.items()}


def agreement_subset(scores: dict, f1: np.ndarray, n_docs: int, keep, plan) -> dict:
    from .a9_layout import fast_stats
    k = len(keep)
    rows = subset_rows(n_docs, keep)
    names = list(scores)
    mat = np.array([scores[n][rows] for n in names])
    fs = f1[rows]
    point = fast_stats(mat, fs, n_sys=k)
    draws = np.array([fast_stats(mat[:, block_rows(idx, k)], fs[block_rows(idx, k)], n_sys=k) for idx in plan])
    out = {"rho": {n: with_ci(point[i, 0], draws[:, i, 0]) for i, n in enumerate(names)},
           "pairwise": {n: with_ci(point[i, 1], draws[:, i, 1]) for i, n in enumerate(names)}, "contrasts": {}}
    for a, b in CONTRASTS:
        ia, ib = names.index(a), names.index(b)
        out["contrasts"][f"{a} - {b}"] = {m: with_ci(point[ia, j] - point[ib, j], draws[:, ia, j] - draws[:, ib, j])
                                          for j, m in enumerate(("rho", "pairwise"))}
    return out


def analyze_cell(c, scen: str, ev, n_boot: int) -> dict:
    from .a8_supplement import resample_plan
    from .a14_qe import auroc, low_quality
    lay = scen == "nl"
    cm, f1 = c.scen[scen]["cmat"], np.asarray(c.scen[scen]["f1"], float)
    y = np.asarray(c.y, bool)
    n_docs = len(c.sl)
    gap = {v: ev[f"{c.name}__{scen}__{v}"] for v in VARIANTS}
    gap[SAT12] = np.where(c.par, 1.0, ev[f"{c.name}__{scen}__{SAT12}"]) if lay else ev[f"{c.name}__{scen}__{SAT12}"]
    gap[B5] = np.where(c.par, 1.0, c.sat_p) if lay else c.sat_p
    scores = item_scores(c, cm, gap)
    scores[B6] = tie_exact(np.asarray(c.scen[scen]["M0"], float))
    plan = resample_plan(np.asarray(c.genre), n_boot)
    cell = {"n_docs": n_docs, "n_items": int(len(f1)), "gaps": int(len(y))}

    # V1 on all outputs and without the SaT family
    cell["subsets"] = {s: agreement_subset(scores, f1, n_docs, keep, plan) for s, keep in SUBSETS.items()}

    # V4: AUROC for the poor quarter (labels fixed)
    low = low_quality(f1)
    pt = {k: auroc(-v, low) for k, v in scores.items()}
    draws = {k: np.array([auroc(-v[block_rows(idx, N_SYS)], low[block_rows(idx, N_SYS)]) for idx in plan]) for k, v in scores.items()}
    cell["auroc"] = {k: with_ci(pt[k], draws[k]) for k in scores}
    cell["auroc_contrasts"] = {f"{a} - {b}": with_ci(pt[a] - pt[b], draws[a] - draws[b]) for a, b in CONTRASTS}
    cell["poor_share"] = float(low.mean())

    # family bias, item level
    rr = {k: rank_residual(v, f1) for k, v in scores.items()}
    rr_draws = {k: np.array([rank_residual(v[block_rows(idx, N_SYS)], f1[block_rows(idx, N_SYS)]) for idx in plan])
                for k, v in scores.items()}
    cell["rank_residual"] = {k: {s: with_ci(rr[k][j], rr_draws[k][:, j]) for j, s in enumerate(SYS)} for k in scores}
    cell["rank_residual_full_minus_nosat"] = {s: with_ci(rr["Full"][j] - rr["-SaT"][j], rr_draws["Full"][:, j] - rr_draws["-SaT"][:, j])
                                              for j, s in enumerate(SYS)}
    uw = {k: undeserved(v, f1) for k, v in scores.items()}

    def rate(w, n, idx=None):
        w, n = (w, n) if idx is None else (w[idx], n[idx])
        with np.errstate(invalid="ignore", divide="ignore"):
            return w.sum(0) / n.sum(0)

    uw_pt = {k: rate(*uw[k]) for k in scores}
    uw_draws = {k: np.array([rate(*uw[k], idx) for idx in plan]) for k in scores}
    cell["undeserved_wins"] = {k: {s: with_ci(uw_pt[k][j], uw_draws[k][:, j]) for j, s in enumerate(SYS)} for k in scores}
    cell["undeserved_pairs"] = {s: int(uw["Full"][1][:, j].sum()) for j, s in enumerate(SYS)}
    d_uw = uw_pt["Full"] - uw_pt["-SaT"]
    d_uw_draws = uw_draws["Full"] - uw_draws["-SaT"]
    cell["undeserved_full_minus_nosat"] = {s: with_ci(d_uw[j], d_uw_draws[:, j]) for j, s in enumerate(SYS)}
    cell["undeserved_did"] = {SYS[t]: with_ci(did(d_uw, t), [did(d, t) for d in d_uw_draws]) for t in (SAT, WTP)}

    # family bias, gap level
    doc_of_gap = np.repeat(np.arange(n_docs), [sl.stop - sl.start for sl in c.sl])
    cell["error_sharing"] = {m: error_sharing(gap[m], cm, y) for m in GAP_EVIDENCE}
    en = {m: exclusive_endorsement(gap[m], cm, y, doc_of_gap, n_docs) for m in GAP_EVIDENCE}
    en_pt = {m: rate(*en[m]) for m in GAP_EVIDENCE}
    en_draws = {m: np.array([rate(*en[m], idx) for idx in plan]) for m in GAP_EVIDENCE}
    cell["exclusive_errors"] = {s: int(en["Full"][1][:, j].sum()) for j, s in enumerate(SYS)}
    cell["endorsement"] = {m: {s: with_ci(en_pt[m][j], en_draws[m][:, j]) for j, s in enumerate(SYS)} for m in GAP_EVIDENCE}
    d_en = en_pt["Full"] - en_pt["-SaT"]
    d_en_draws = en_draws["Full"] - en_draws["-SaT"]
    cell["endorsement_full_minus_nosat"] = {s: with_ci(d_en[j], d_en_draws[:, j]) for j, s in enumerate(SYS)}
    cell["endorsement_did"] = {SYS[t]: with_ci(did(d_en, t), [did(d, t) for d in d_en_draws]) for t in (SAT, WTP)}
    d_sat = en_pt[SAT12] - en_pt["-SaT"]
    cell["endorsement_sat12_did"] = {SYS[t]: with_ci(did(d_sat, t), [did(d, t) for d in en_draws[SAT12] - en_draws["-SaT"]])
                                     for t in (SAT, WTP)}
    return cell, scores


def _analyze_corpus(task: tuple[str, int]) -> tuple[str, dict, dict]:
    from .a6_data import logo_folds
    from .a9_layout import fast_stats
    from .a13_baselines import load_corpus, sat_platt
    name, n_boot = task
    started = time.time()
    ev = np.load(EVIDENCE)
    classic = json.loads((ROOT / "results/a13/classic.json").read_text())["corpora"]
    gum = load_corpus("gum")
    gum_fold = logo_folds(gum.docs)
    c = gum if name == "gum" else load_corpus(name)
    c.sat_p = sat_platt(gum, c, gum_fold)
    cells, checks = {}, {}
    for scen in c.scen:
        cell, scores = analyze_cell(c, scen, ev, n_boot)
        table = classic.get(name, {}).get("scenarios", {}).get(scen, {}).get("table", {})
        f1 = np.asarray(c.scen[scen]["f1"], float)
        chk = {}
        for ours, theirs in (("Full", "Ours"), (B5, "SaT-12l-sm probabilities")):
            if theirs in table:
                chk[theirs] = abs(float(fast_stats(np.array([scores[ours]]), f1)[0, 0]) - table[theirs]["global_spearman"][0])
        if chk and max(chk.values()) > 1e-6:
            raise RuntimeError(f"{name}/{scen} does not reproduce amendment 13: {chk}")
        cells[scen], checks[f"{name}/{scen}"] = cell, chk
    print(json.dumps({"status": "A15_CORPUS", "corpus": name, "seconds": round(time.time() - started, 1)}), flush=True)
    return name, cells, checks


def analyze(args) -> None:
    import multiprocessing as mp
    info = json.loads(FIT.read_text())
    worst = max(info["integrity_max_abs_diff"].values())
    if worst > TOL_FIT:
        raise RuntimeError(f"fit.json reports a failed integrity check ({worst:.2e}); refusing to analyze")
    report = {"note": "Amendment 15, post hoc (P). Re-used test corpora keep their R label.",
              "fit_integrity_max_abs_diff": info["integrity_max_abs_diff"], "coefficients": coefficient_summary(info),
              "integrity_vs_a13": {}, "corpora": {}}
    tasks = [(n, args.bootstrap) for n in args.corpora]
    with mp.get_context("spawn").Pool(min(len(tasks), args.workers)) as pool:
        results = pool.map(_analyze_corpus, tasks)
    for name, cells, checks in results:
        report["corpora"][name] = cells
        report["integrity_vs_a13"].update(checks)
    RESULTS.mkdir(parents=True, exist_ok=True)
    (RESULTS / "report.json").write_text(json.dumps(report, ensure_ascii=False, indent=1) + "\n")
    (RESULTS / "summary.md").write_text(summary(report))
    print(json.dumps({"status": "A15_DONE"}), flush=True)


def coefficient_summary(info: dict) -> dict:
    """Standardized coefficients of the full fusion fitted on all of GUM train: single sources and group norms."""
    out = {}
    for scen in SETTING:
        co = info["coefficients"].get(f"{scen}/Full")
        if not co:
            continue
        th = np.array(co["standardized_theta"])
        groups = column_groups(len(th), scen == "nl")
        out[scen] = {g: (float(th[c[0]]) if len(c) == 1 else float(np.linalg.norm(th[c]))) for g, c in groups.items()}
        out[scen]["_note"] = "single sources: coefficient; rules / ngram: L2 norm of the group's coefficients"
    return out


# ------------------------------------------------------------------ summary (Chinese)
LABEL = {"gum": "GUM (D)", "gentle": "GENTLE (R)", "lines": "LinES test (R)", "ewt": "EWT test (R)", "ewtdev": "EWT dev (T)",
         "linesx": "LinES train+dev (T)"}
ORDER = ("ewtdev", "linesx", "gentle", "ewt", "lines", "gum")


def _ci(v, d=3, sign=False) -> str:
    f = (lambda x: f"{x:+.{d}f}") if sign else (lambda x: f"{x:.{d}f}")
    return f"{f(v[0])} [{f(v[1])}, {f(v[2])}]" if len(v) > 2 else f(v[0])


def summary(r: dict) -> str:
    L = ["# 修订 15（事后分析 P）：SaT 的贡献归因与同族偏差", "",
         f"完整性：完整重训与冻结证据逐空隙最大差 {max(r['fit_integrity_max_abs_diff'].values()):.1e}；"
         f"与修订 13 的全局 Spearman 最大差 {max((max(v.values()) for v in r['integrity_vs_a13'].values() if v), default=0):.1e}。", ""]
    for scen, co in r["coefficients"].items():
        L.append(f"完整评估器（{scen}）标准化系数：" + "，".join(f"{k} {v:+.2f}" if k in ('probe', 'sat', 'mb', 'par') else f"{k} ‖·‖ {v:.2f}"
                                                for k, v in co.items() if not k.startswith("_")))
    L.append("")
    for scen in ("flat", "nl"):
        cols = [n for n in ORDER if scen in r["corpora"].get(n, {})]
        if not cols:
            continue
        L += [f"## V1 全局 Spearman（{'无换行' if scen == 'flat' else '带版式'}；全部条目）", "",
              "| 评估器 | " + " | ".join(LABEL[n] for n in cols) + " |", "|---|" + "---:|" * len(cols)]
        for k in EVALS:
            L.append(f"| {k} | " + " | ".join(f"{r['corpora'][n][scen]['subsets']['all']['rho'][k][0]:.3f}" for n in cols) + " |")
        L += ["", "配对差（95% CI）：", ""]
        for a, b in CONTRASTS:
            key = f"{a} - {b}"
            L.append(f"- {key}：" + "；".join(f"{LABEL[n]} {_ci(r['corpora'][n][scen]['subsets']['all']['contrasts'][key]['rho'], sign=True)}"
                                             for n in cols))
        L += ["", "### 去掉同族输出后（全局 Spearman；完整 / −SaT / B5；完整 − B5、完整 − (−SaT)）", ""]
        for s in ("no SaT-3l-sm", "no SaT family"):
            L.append(f"- {s}：" + "；".join(
                f"{LABEL[n]} {r['corpora'][n][scen]['subsets'][s]['rho']['Full'][0]:.3f} / "
                f"{r['corpora'][n][scen]['subsets'][s]['rho']['-SaT'][0]:.3f} / {r['corpora'][n][scen]['subsets'][s]['rho'][B5][0]:.3f}"
                f"（{_ci(r['corpora'][n][scen]['subsets'][s]['contrasts']['Full - ' + B5]['rho'], sign=True)}；"
                f"{_ci(r['corpora'][n][scen]['subsets'][s]['contrasts']['Full - -SaT']['rho'], sign=True)}）" for n in cols))
        L += ["", "### V4 AUROC（最差四分之一）", "", "| 评估器 | " + " | ".join(LABEL[n] for n in cols) + " |", "|---|" + "---:|" * len(cols)]
        for k in EVALS:
            L.append(f"| {k} | " + " | ".join(f"{r['corpora'][n][scen]['auroc'][k][0]:.3f}" for n in cols) + " |")
        L += ["", "### 同族偏差", ""]
        for n in cols:
            c = r["corpora"][n][scen]
            L += [f"**{LABEL[n]}**", "", "| 评估器 | " + " | ".join(f"秩残差 {s}" for s in SYS) + " | " +
                  " | ".join(f"不应得胜出 {s}" for s in SYS) + " |", "|---|" + "---:|" * (2 * len(SYS))]
            for k in ("Full", "-SaT", "-SaT -ModernBERT", SAT12, B5, B6):
                L.append(f"| {k} | " + " | ".join(f"{c['rank_residual'][k][s][0]:+.3f}" for s in SYS) + " | " +
                         " | ".join(f"{c['undeserved_wins'][k][s][0]:.3f}" for s in SYS) + " |")
            L += ["", "完整 − (−SaT)：秩残差 " + "，".join(f"{s} {_ci(c['rank_residual_full_minus_nosat'][s], sign=True)}" for s in SYS) +
                  "；不应得胜出 " + "，".join(f"{s} {_ci(c['undeserved_full_minus_nosat'][s], sign=True)}" for s in SYS) +
                  "；双重差分 " + "，".join(f"{s} {_ci(v, sign=True)}" for s, v in c["undeserved_did"].items()), "",
                  "独占错误数：" + "，".join(f"{s} {v}" for s, v in c["exclusive_errors"].items()), "",
                  "| 证据 | " + " | ".join(f"认可 {s}" for s in SYS) + " | " + " | ".join(f"共享错误 {s}" for s in SYS) + " |",
                  "|---|" + "---:|" * (2 * len(SYS))]
            for m in GAP_EVIDENCE:
                L.append(f"| {m} | " + " | ".join(f"{c['endorsement'][m][s][0]:.3f}" for s in SYS) + " | " +
                         " | ".join(f"{c['error_sharing'][m][s]['shared']:.3f}" for s in SYS) + " |")
            L += ["", "认可度 完整 − (−SaT)：" + "，".join(f"{s} {_ci(c['endorsement_full_minus_nosat'][s], sign=True)}" for s in SYS) +
                  "；双重差分（对 Punkt/Stanza）" + "，".join(f"{s} {_ci(v, sign=True)}" for s, v in c["endorsement_did"].items()) +
                  "；SaT-12l − (−SaT) 双重差分 " + "，".join(f"{s} {_ci(v, sign=True)}" for s, v in c["endorsement_sat12_did"].items()), ""]
    return "\n".join(L) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--stage", choices=["fit", "analyze", "all"], default="all")
    parser.add_argument("--corpora", nargs="*", default=list(NAMES))
    parser.add_argument("--bootstrap", type=int, default=1000)
    parser.add_argument("--threads", type=int, default=16)
    parser.add_argument("--workers", type=int, default=8, help="parallel refits / corpora (threads are split among them)")
    parser.add_argument("--resume", action="store_true", help="keep refits checkpointed in results/a15/parts/")
    args = parser.parse_args()
    if args.stage in ("fit", "all"):
        fit(args)
    if args.stage in ("analyze", "all"):
        analyze(args)


if __name__ == "__main__":
    main()
