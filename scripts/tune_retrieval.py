#!/usr/bin/env python
"""Tune retrieval/verifier settings on val, then score the test split once (vidquery.tuning).

    python scripts/tune_retrieval.py tune --queries data/mot17_groot_queries.jsonl --split val \
        --params-out results/eval-params.yaml --md results/eval-val.md
    python scripts/tune_retrieval.py test --queries data/mot17_groot_queries.jsonl --split test \
        --params results/eval-params.yaml --md results/eval.md --json results/eval.json
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import logging
import os
from pathlib import Path
from typing import Any

import yaml

from vidquery.config import load_config
from vidquery.evaluation import load_queries
from vidquery.pipeline import VidQuery
from vidquery.tuning import frozen_params, results_table, run_test, tune, write_yaml


def _parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("mode", choices=["tune", "test"])
    p.add_argument("--queries", type=Path, required=True)
    p.add_argument("--split", required=True)
    p.add_argument("--config", "-c")
    p.add_argument("--set", dest="overrides", action="append", default=[])
    p.add_argument("--no-verifier", action="store_true")
    p.add_argument("--params-out", type=Path, help="tune: frozen settings (YAML)")
    p.add_argument("--params", type=Path, help="test: settings frozen by tune")
    p.add_argument("--md", type=Path, required=True)
    p.add_argument("--json", type=Path)
    p.add_argument("--vlm-memory", type=Path, help="JSON with measured vLLM GPU memory")
    p.add_argument("--force", action="store_true", help="test: overwrite an existing report")
    return p


def _header(title: str, n: int, videos: list[str]) -> list[str]:
    job = os.environ.get("SLURM_JOB_ID", "local")
    return [
        f"# {title}",
        "",
        f"{dt.date.today()}, job {job}. {n} queries; search restricted to {', '.join(videos)}.",
        "",
    ]


def _memory_lines(path: Path | None) -> list[str]:
    if not path or not path.exists():
        return []
    mem: dict[str, Any] = json.loads(path.read_text())
    return ["", "vLLM GPU memory: " + ", ".join(f"{k} {v}" for k, v in mem.items()) + "."]


def main() -> int:
    args = _parser().parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    all_specs = load_queries(args.queries)
    specs = [s for s in all_specs if s.split == args.split]
    if not specs:
        raise SystemExit(f"No queries with split={args.split!r} in {args.queries}")
    labelled = sorted({v for s in all_specs for v in s.video_ids})
    settings = load_config(args.config, args.overrides)
    engine = VidQuery(settings)
    use_verifier = not args.no_verifier
    if use_verifier and not engine.verifier.health():
        raise SystemExit(f"Verifier at {settings.verifier.base_url} is unreachable")

    if args.mode == "tune":
        report = tune(engine, specs, labelled, use_verifier=use_verifier)
        params = frozen_params(report, settings.verifier.model if use_verifier else None)
        write_yaml(params, args.params_out or args.md.with_suffix(".yaml"))
        rows = sorted(report["retrieval_sweep"], key=lambda r: -r["objective"])[:10]
        lines = _header("Val tuning (GroOT queries)", len(specs), labelled)
        lines += [f"Chosen: `{json.dumps(params)}`", "", "Top 10 retrieval settings:", ""]
        cols = ["top_k", "merge_gap_s", "max_segment_s", "objective", "R@1@0.3", "R@5@0.3",
                "R@10@0.3", "R@1@0.5", "SegHit@10@0.3"]  # fmt: skip
        lines += ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
        lines += ["| " + " | ".join(_fmt(r.get(c)) for c in cols) + " |" for r in rows]
        if report.get("verifier_sweep"):
            vcols = ["mode", "alpha", "threshold", "objective", "R@1@0.3", "R@5@0.3", "R@10@0.3"]
            lines += ["", "Verifier sweep (cached p(yes), best retrieval setting):", ""]
            lines += ["| " + " | ".join(vcols) + " |", "|" + "---|" * len(vcols)]
            lines += [
                "| " + " | ".join(_fmt(r.get(c)) for c in vcols) + " |"
                for r in report["verifier_sweep"]
            ]
            lat = report["verifier_latency_ms"]
            lines += [
                "",
                f"Verifier latency per query: p50 {lat['per_query_p50']:.0f} ms, "
                f"p95 {lat['per_query_p95']:.0f} ms ({lat['images']} images).",
            ]
        lines += _memory_lines(args.vlm_memory)
        args.md.parent.mkdir(parents=True, exist_ok=True)
        args.md.write_text("\n".join(lines) + "\n")
        if args.json:
            args.json.write_text(json.dumps(report, indent=1, default=str))
        print("\n".join(lines))
        return 0

    if args.md.exists() and not args.force:
        raise SystemExit(f"{args.md} exists: the test split is scored once (use --force)")
    if not args.params:
        raise SystemExit("test needs --params from the tune step")
    params = yaml.safe_load(args.params.read_text())
    result = run_test(engine, specs, params, use_verifier=use_verifier)
    lines = _header("Retrieval eval: GroOT queries, MOT17 test split", len(specs),
                    params["search_videos"])  # fmt: skip
    lines += [f"Settings frozen on val ({args.params.name}): `{json.dumps(params['query'])}`"]
    if params.get("verifier"):
        lines += [f"Verifier: `{json.dumps(params['verifier'])}`"]
    lines += ["", results_table(result["runs"])]
    if "verifier_latency_ms" in result:
        lat = result["verifier_latency_ms"]
        lines += [
            "",
            f"Verifier latency: p50 {lat['per_query_p50']:.0f} ms and p95 "
            f"{lat['per_query_p95']:.0f} ms per query; {lat['per_image_mean']:.1f} ms per image "
            f"on average ({lat['images']} images, concurrent requests).",
        ]
    lines += _memory_lines(args.vlm_memory)
    args.md.parent.mkdir(parents=True, exist_ok=True)
    args.md.write_text("\n".join(lines) + "\n")
    if args.json:
        args.json.write_text(json.dumps(result, indent=1, default=str))
    print("\n".join(lines))
    return 0


def _fmt(v: Any) -> str:
    if isinstance(v, float):
        return f"{v:.3f}"
    return "–" if v is None else str(v)


if __name__ == "__main__":
    raise SystemExit(main())
