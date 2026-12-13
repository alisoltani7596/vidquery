"""Service configuration from environment variables (12-factor; Cloud Run sets them)."""

from __future__ import annotations

import os
from typing import Literal

from pydantic import BaseModel, Field


class ServiceSettings(BaseModel):
    library_uri: str = Field(
        "data/library", description="Bundle root: local dir or gs://bucket/prefix."
    )
    text_encoder_uri: str | None = Field(
        None, description="Text encoder dir (model.onnx + tokenizer.json); default: bundle's."
    )
    vector_backend: Literal["faiss", "lancedb"] = "faiss"
    lancedb_uri: str | None = Field(None, description="LanceDB database URI (gs:// or local).")
    lancedb_table: str = "library"
    lancedb_local_copy: bool = Field(
        True,
        description="Copy a gs:// LanceDB database to cache_dir at startup and query the copy "
        "(the library is ~23 MB; querying GCS directly costs ~0.8 s per search).",
    )
    query_cache_size: int = Field(512, ge=0, description="Text embeddings kept per instance.")
    media_base_url: str | None = Field(
        None, description="Public base URL of the media bucket; None serves media from the api."
    )
    cache_dir: str = "/tmp/vidquery-cache"
    threads: int | None = Field(None, description="ONNX Runtime intra-op threads (default: CPUs).")

    # search (frozen on val by scripts/tune_retrieval.py: results/eval-params.yaml)
    top_k: int = 100
    merge_gap_s: float = 3.0
    score_margin: float | None = 0.05
    min_score: float | None = Field(
        0.095,
        description="Cosine floor: below it a search returns nothing rather than the nearest "
        "crops (scripts/tune_search.py on val: results/search-tuning.md).",
    )
    max_segments: int = 10
    max_query_chars: int = 300

    # llm / agent
    llm_url: str | None = None
    llm_model: str = "Qwen/Qwen3.5-4B"
    llm_auth: Literal["none", "google-id-token"] = "none"
    llm_timeout_s: float = 120.0
    agent_max_steps: int = 6
    agent_daily_cap: int = 200
    agent_counter_uri: str | None = Field(
        None, description="gs://bucket/prefix for the durable daily agent-call counter."
    )
    # llm cost guard (LlmBudget): estimated from call times, no billing-data lag
    llm_budget_usd: float = Field(12.0, ge=0, description="Monthly cap on estimated llm cost.")
    llm_cost_per_hour: float = Field(1.05, ge=0, description="Instance cost while billed.")
    llm_idle_tail_s: float = Field(900.0, ge=0, description="Billed idle time after a request.")
    llm_startup_s: float = Field(180.0, ge=0, description="Billed start-up time per cold start.")
    llm_daily_wakes: int = Field(2, ge=0, description="Cold starts allowed per UTC day.")
    llm_warm_s: float = Field(
        900.0, ge=0, description="How long an idle llm instance stays up (cold-start estimate)."
    )

    # guardrails
    rate_limit_search_per_min: int = 30
    rate_limit_agent_per_min: int = 4
    rate_limit_agent_burst: int = 2
    max_body_bytes: int = 16_384

    # telemetry
    log_json: bool = True
    trace_exporter: Literal["none", "gcp", "console"] = "none"
    service_name: str = "vidquery-api"

    @classmethod
    def from_env(cls, prefix: str = "VQ_") -> ServiceSettings:
        data = {}
        for name in cls.model_fields:
            raw = os.environ.get(prefix + name.upper())
            if raw is not None:
                data[name] = None if raw == "" else raw
        return cls.model_validate(data)
