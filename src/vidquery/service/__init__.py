"""The CPU demo service: search, geolocation and an agent over a fixed library bundle.

Separate from ``vidquery.api`` (the full ingest/query engine): it never loads torch, reads the
library built by ``scripts/build_library.py`` (local directory or ``gs://``), encodes queries with
the ONNX text encoder on the CPU and searches a :class:`~vidquery.service.vectorstore.VectorStore`
(LanceDB on GCS in production, FAISS locally).
"""

from __future__ import annotations
