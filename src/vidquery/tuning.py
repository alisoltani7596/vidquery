"""Tune retrieval and verifier settings on the val queries, then evaluate the test queries once.

``tune`` sweeps ``query.top_k`` x ``query.merge_gap_s`` x ``query.max_segment_s`` with the
verifier off, keeps the best by the objective (mean of R@1/5/10 over tIoU 0.3 and 0.5, ties
broken by SegHit@10 at tIoU 0.3, then grid order), asks the VLM once per val query for p(yes) of
its top segments, and sweeps the verifier's mode/alpha/threshold on those cached scores. The
frozen settings go to a YAML file. ``test`` loads them, runs the test queries with and without
the verifier, and refuses to overwrite an existing report so the test split is scored once.

The search is restricted to ``search_videos`` (the videos that have ground truth): videos
without labels would turn correct retrievals into misses.
"""

from __future__ import annotations

import itertools
import json
import logging
import statistics
import time
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml

from vidquery.evaluation import QuerySpec, score_query
from vidquery.pipeline import VidQuery
from vidquery.types import Segment
from vidquery.verify import apply_verifier

log = logging.getLogger(__name__)

KS = (1, 5, 10)
TIOUS = (0.3, 0.5)
RETRIEVAL_GRID: dict[str, list[Any]] = {
    "top_k": [100, 200, 300, 500, 1000],
    "merge_gap_s": [0.5, 1.0, 1.5, 2.0, 3.0],
    "max_segment_s": [None, 4.0, 8.0, 16.0],
}
VERIFIER_GRID: list[dict[str, Any]] = [
    {"mode": "rerank", "alpha": a} for a in (0.25, 0.5, 0.7, 0.85, 1.0)
] + [{"mode": "filter", "threshold": t} for t in (0.1, 0.2, 0.3, 0.5, 0.7)]


def summarize(
    results: Mapping[str, Sequence[Segment]],
    specs: Sequence[QuerySpec],
    ks: Sequence[int] = KS,
    tious: Sequence[float] = TIOUS,
) -> dict[str, float]:
    """R@k, SegHit@max(k) and MRR per tIoU, plus the tuning objective."""
    out: dict[str, float] = {}
    recalls = []
    for tiou in tious:
        rows = [score_query(list(results[s.id or ""]), s, ks, tiou) for s in specs]
        n = max(1, len(rows))
        total_gt = max(1, sum(r["num_gt"] for r in rows))
        for k in ks:
            out[f"R@{k}@{tiou:g}"] = sum(r[f"recall@{k}"] for r in rows) / n
            recalls.append(out[f"R@{k}@{tiou:g}"])
        k_max = max(ks)
        out[f"SegHit@{k_max}@{tiou:g}"] = sum(r[f"covered@{k_max}"] for r in rows) / total_gt
        out[f"MRR@{tiou:g}"] = sum(r["rr"] for r in rows) / n
    out["objective"] = sum(recalls) / max(1, len(recalls))
    return out


def _key(summary: Mapping[str, float], ks: Sequence[int] = KS) -> tuple[float, float]:
    return (round(summary["objective"], 6), round(summary[f"SegHit@{max(ks)}@0.3"], 6))


@dataclass
class Retrieval:
    segments: dict[str, list[Segment]] = field(default_factory=dict)
    latency_ms: list[float] = field(default_factory=list)


def retrieve(
    engine: VidQuery, specs: Sequence[QuerySpec], search_videos: list[str], max_segments: int
) -> Retrieval:
    out = Retrieval()
    for s in specs:
        t0 = time.perf_counter()
        res = engine.query(s.query, max_segments, verify=False, video_ids=search_videos)
        out.latency_ms.append((time.perf_counter() - t0) * 1000)
        out.segments[s.id or ""] = res.segments
    return out


def set_query_params(engine: VidQuery, params: Mapping[str, Any]) -> None:
    for name, value in params.items():
        setattr(engine.settings.query, name, value)


@dataclass
class VerifierScores:
    p_yes: dict[str, list[float | None]] = field(default_factory=dict)
    query_ms: list[float] = field(default_factory=list)
    images: int = 0


def score_with_verifier(
    engine: VidQuery, specs: Sequence[QuerySpec], results: Mapping[str, Sequence[Segment]]
) -> VerifierScores:
    """p(yes) for the top ``verifier.top_n`` segments of every query, timed per query."""
    out = VerifierScores()
    verifier = engine.verifier
    for s in specs:
        segs = results[s.id or ""]
        t0 = time.perf_counter()
        out.p_yes[s.id or ""] = verifier.score_head(s.query, segs, engine.load_hit_image)
        out.query_ms.append((time.perf_counter() - t0) * 1000)
        out.images += min(len(segs), verifier.cfg.top_n) * verifier.cfg.hits_per_segment
    return out


def apply_all(
    results: Mapping[str, Sequence[Segment]],
    scores: VerifierScores,
    params: Mapping[str, Any],
) -> dict[str, list[Segment]]:
    return {
        qid: apply_verifier(
            segs,
            scores.p_yes[qid],
            params.get("mode", "rerank"),
            params.get("alpha", 0.7),
            params.get("threshold", 0.5),
        )
        for qid, segs in results.items()
    }


def _pct(values: Sequence[float], q: float) -> float:
    if not values:
        return float("nan")
    ordered = sorted(values)
    return ordered[min(len(ordered) - 1, int(q * len(ordered)))]


def tune(
    engine: VidQuery,
    specs: Sequence[QuerySpec],
    search_videos: list[str],
    grid: Mapping[str, Sequence[Any]] = RETRIEVAL_GRID,
    verifier_grid: Sequence[Mapping[str, Any]] = VERIFIER_GRID,
    use_verifier: bool = True,
) -> dict[str, Any]:
    max_segments = max(KS)
    names = list(grid)
    rows = []
    best: tuple[tuple[float, float], dict[str, Any], Retrieval] | None = None
    for values in itertools.product(*(grid[n] for n in names)):
        params = dict(zip(names, values, strict=True))
        set_query_params(engine, params)
        ret = retrieve(engine, specs, search_videos, max_segments)
        summary = summarize(ret.segments, specs)
        rows.append({**params, **summary})
        if best is None or _key(summary) > best[0]:
            best = (_key(summary), params, ret)
    assert best is not None
    _, best_params, best_ret = best
    set_query_params(engine, best_params)
    report: dict[str, Any] = {
        "query": best_params,
        "retrieval_sweep": rows,
        "retrieval_best": summarize(best_ret.segments, specs),
        "search_videos": search_videos,
        "num_queries": len(specs),
    }
    if not use_verifier:
        report["verifier"] = None
        return report
    scores = score_with_verifier(engine, specs, best_ret.segments)
    vrows = []
    vbest: tuple[tuple[float, float], Mapping[str, Any]] | None = None
    for vparams in verifier_grid:
        summary = summarize(apply_all(best_ret.segments, scores, vparams), specs)
        vrows.append({**vparams, **summary})
        if vbest is None or _key(summary) > vbest[0]:
            vbest = (_key(summary), vparams)
    assert vbest is not None
    # Use the verifier only if it beats embedding-only retrieval on val.
    keep = vbest[0] > _key(report["retrieval_best"])
    report["verifier"] = {**vbest[1], "enabled": keep}
    report["verifier_sweep"] = vrows
    report["verifier_latency_ms"] = {
        "per_query_p50": _pct(scores.query_ms, 0.5),
        "per_query_p95": _pct(scores.query_ms, 0.95),
        "images": scores.images,
    }
    return report


def frozen_params(report: Mapping[str, Any], model: str | None) -> dict[str, Any]:
    out: dict[str, Any] = {
        "query": dict(report["query"]),
        "search_videos": list(report["search_videos"]),
        "objective": "mean R@1/5/10 over tIoU 0.3 and 0.5 on val; ties: SegHit@10 at 0.3",
    }
    if report.get("verifier"):
        out["verifier"] = {**report["verifier"], "model": model}
    return out


def run_test(
    engine: VidQuery,
    specs: Sequence[QuerySpec],
    params: Mapping[str, Any],
    use_verifier: bool = True,
) -> dict[str, Any]:
    set_query_params(engine, params["query"])
    search_videos = list(params["search_videos"])
    ret = retrieve(engine, specs, search_videos, max(KS))
    runs: dict[str, Any] = {
        "embedding only": {
            **summarize(ret.segments, specs),
            "latency_p50_ms": statistics.median(ret.latency_ms),
        }
    }
    vcfg = params.get("verifier")
    out: dict[str, Any] = {"num_queries": len(specs), "params": dict(params), "runs": runs}
    if use_verifier and vcfg:
        scores = score_with_verifier(engine, specs, ret.segments)
        verified = apply_all(ret.segments, scores, vcfg)
        runs["with VLM verifier"] = {
            **summarize(verified, specs),
            "latency_p50_ms": statistics.median(
                r + v for r, v in zip(ret.latency_ms, scores.query_ms, strict=True)
            ),
        }
        out["verifier_latency_ms"] = {
            "per_query_p50": _pct(scores.query_ms, 0.5),
            "per_query_p95": _pct(scores.query_ms, 0.95),
            "per_image_mean": sum(scores.query_ms) / max(1, scores.images),
            "images": scores.images,
        }
        out["per_query"] = {
            qid: {"retrieved": _brief(ret.segments[qid]), "verified": _brief(verified[qid])}
            for qid in ret.segments
        }
    else:
        out["per_query"] = {qid: {"retrieved": _brief(s)} for qid, s in ret.segments.items()}
    return out


def _brief(segs: Sequence[Segment]) -> list[dict[str, Any]]:
    return [
        {
            "video_id": s.video_id,
            "start": round(s.start, 2),
            "end": round(s.end, 2),
            "score": round(s.score, 4),
            "verifier": s.verifier_score,
        }
        for s in segs[: max(KS)]
    ]


def results_table(runs: Mapping[str, Mapping[str, float]], tious: Sequence[float] = TIOUS) -> str:
    k_max = max(KS)
    head = ["setting", "tIoU"] + [f"R@{k}" for k in KS] + [f"SegHit@{k_max}", "MRR", "p50 ms"]
    lines = ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
    for name, s in runs.items():
        for tiou in tious:
            t = f"{tiou:g}"
            cells = [name, t] + [f"{s[f'R@{k}@{t}']:.3f}" for k in KS]
            cells += [f"{s[f'SegHit@{k_max}@{t}']:.3f}", f"{s[f'MRR@{t}']:.3f}"]
            cells.append(f"{s.get('latency_p50_ms', float('nan')):.1f}")
            lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


def write_yaml(data: Mapping[str, Any], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(yaml.safe_dump(json.loads(json.dumps(data)), sort_keys=False))
