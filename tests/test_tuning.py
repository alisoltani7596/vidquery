"""Val tuning / test evaluation (vidquery.tuning) on the synthetic video, verifier stubbed."""

from __future__ import annotations

from pathlib import Path

from vidquery.config import Settings
from vidquery.evaluation import QuerySpec
from vidquery.pipeline import VidQuery
from vidquery.synthetic import SCRIPT
from vidquery.tuning import (
    VerifierScores,
    apply_all,
    frozen_params,
    results_table,
    run_test,
    summarize,
    tune,
)
from vidquery.types import Segment
from vidquery.verify import apply_verifier


def _seg(start: float, score: float) -> Segment:
    return Segment(video_id="v", start=start, end=start + 1, score=score, retrieval_score=score,
                   num_hits=1)  # fmt: skip


def test_apply_verifier_modes() -> None:
    segs = [_seg(0, 0.9), _seg(5, 0.8), _seg(9, 0.7)]
    p = [0.1, 0.9, None]
    rerank = apply_verifier(segs, p, "rerank", alpha=1.0)
    assert [s.start for s in rerank] == [5, 9, 0]  # None counts as neutral (0.5)
    kept = apply_verifier(segs, p, "filter", threshold=0.5)
    assert [s.start for s in kept] == [5, 9]
    assert [s.start for s in apply_verifier(segs, [None, None], "rerank")] == [0, 5, 9]
    assert segs[0].verifier_score is None  # inputs are not modified


def test_summarize_tious() -> None:
    spec = QuerySpec(id="q", query="x", video_id="v", gt=[(5.0, 7.0)])
    out = summarize({"q": [_seg(0, 0.9), _seg(5.5, 0.8)]}, [spec])
    assert out["R@1@0.3"] == 0.0 and out["R@5@0.3"] == 1.0  # [5.5, 6.5] vs [5, 7]: IoU 0.5
    assert out["R@5@0.5"] == 1.0 and out["MRR@0.3"] == 0.5
    assert 0 < out["objective"] < 1


def test_tune_and_test(mock_settings: Settings, synthetic_video: Path) -> None:
    engine = VidQuery(mock_settings)
    engine.ingest(synthetic_video)
    specs = [
        QuerySpec(
            id=f"q{i}",
            query=f"a person in {a.color_name}",
            video_id="synthetic",
            gt=[(a.start, a.end)],
        )
        for i, a in enumerate(SCRIPT)
    ]
    grid = {"top_k": [50], "merge_gap_s": [0.5, 1.5], "max_segment_s": [None, 2.0]}
    report = tune(engine, specs, ["synthetic"], grid=grid, use_verifier=False)
    assert len(report["retrieval_sweep"]) == 4
    assert report["retrieval_best"]["R@1@0.3"] == 1.0
    params = frozen_params(report, None)
    assert params["search_videos"] == ["synthetic"] and "verifier" not in params
    result = run_test(engine, specs, params, use_verifier=False)
    assert result["runs"]["embedding only"]["R@1@0.3"] == 1.0
    assert "| embedding only | 0.5 |" in results_table(result["runs"])

    # Cached verifier scores are applied without new VLM calls.
    segs = {"q0": [_seg(0, 0.9), _seg(5, 0.8)]}
    scores = VerifierScores(p_yes={"q0": [0.0, 1.0]})
    assert [s.start for s in apply_all(segs, scores, {"mode": "rerank", "alpha": 1.0})["q0"]] == [
        5,
        0,
    ]
