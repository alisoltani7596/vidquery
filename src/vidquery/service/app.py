"""FastAPI app for the CPU demo service.

    VQ_LIBRARY_URI=data/library uvicorn vidquery.service.app:app --port 8080

Endpoints: ``GET /`` (the demo page), ``GET /search``, ``GET /locate/{video_id}``
(+ ``/map``), ``GET /videos``, ``GET /health``, ``GET /metrics``; ``/media/...`` only when no
public media bucket is configured (local runs); ``POST /agent`` (JSON) and
``POST /agent/stream`` (server-sent events with progress, including a "GPU warming up" state)
when an llm is configured.
"""

from __future__ import annotations

import logging
import mimetypes
import time
import uuid
from collections.abc import AsyncIterator, Awaitable, Callable
from contextlib import asynccontextmanager
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException, Query, Request, Response, status
from fastapi.responses import HTMLResponse, JSONResponse, StreamingResponse
from prometheus_client import CONTENT_TYPE_LATEST, generate_latest
from pydantic import BaseModel, Field

from vidquery import __version__
from vidquery.service import storage
from vidquery.service.catalog import Catalog
from vidquery.service.guard import DailyCap, JsonState, LlmBudget, RateLimiter, client_ip
from vidquery.service.search import SearchEngine, SearchResult
from vidquery.service.settings import ServiceSettings
from vidquery.service.telemetry import PROCESS_START, Metrics, setup_logging, setup_tracing

log = logging.getLogger("vidquery.service")


class AgentRequest(BaseModel):
    question: str = Field(..., min_length=1, max_length=500)


@dataclass
class Components:
    catalog: Catalog
    engine: SearchEngine
    startup: dict[str, Any] = field(default_factory=dict)
    llm: Any = None  # vidquery.service.llm.LLMClient (or a test double) when an llm is configured
    frames: Any = None  # vidquery.service.frames.FrameSource


def build_components(settings: ServiceSettings) -> Components:
    """Load everything from the library (local dir or gs://). Timed for the cold-start report."""
    from vidquery.service.textenc import load_text_encoder
    from vidquery.service.vectorstore import open_store

    t0 = time.perf_counter()
    catalog = Catalog(settings.library_uri, settings.media_base_url)
    t_catalog = time.perf_counter() - t0

    t0 = time.perf_counter()
    enc_uri = settings.text_encoder_uri or storage.join(settings.library_uri, "text_encoder")
    encoder, enc_info = load_text_encoder(enc_uri, settings.cache_dir, settings.threads)
    t_encoder = time.perf_counter() - t0

    t0 = time.perf_counter()
    parquet = None
    if settings.vector_backend == "faiss":
        uri = storage.join(settings.library_uri, "embeddings.parquet")
        if storage.is_gcs(uri):
            local, _ = storage.local_dir(settings.library_uri.rstrip("/"), settings.cache_dir)
            parquet = str(local / "embeddings.parquet")
        else:
            parquet = uri
    copy_dir = Path(settings.cache_dir) / "lancedb" if settings.lancedb_local_copy else None
    store = open_store(
        settings.vector_backend,
        parquet,
        settings.lancedb_uri,
        settings.lancedb_table,
        local_copy_dir=copy_dir,
    )
    t_store = time.perf_counter() - t0

    t0 = time.perf_counter()
    engine = SearchEngine(settings, encoder, store, catalog)  # loads every crop for the tracker
    t_engine = time.perf_counter() - t0
    llm = None
    if settings.llm_url:
        from vidquery.service.llm import LLMClient

        llm = LLMClient(
            settings.llm_url, settings.llm_model, settings.llm_auth, settings.llm_timeout_s
        )
    from vidquery.service.frames import FrameSource

    frames = FrameSource(catalog, settings.cache_dir)
    t0 = time.perf_counter()
    engine.encode("warm up")  # first ONNX run allocates; keep it out of the first request
    t_warm = time.perf_counter() - t0
    startup = {
        "catalog_s": round(t_catalog, 2),
        "text_encoder": enc_info,
        "text_encoder_total_s": round(t_encoder, 2),
        "vector_store_s": round(t_store, 2),
        "detections_s": round(t_engine, 2),
        "warmup_s": round(t_warm, 2),
        "store": {"backend": store.name, "rows": len(store), "crops": len(engine.detections)},
    }
    return Components(catalog=catalog, engine=engine, startup=startup, llm=llm, frames=frames)


def create_app(
    settings: ServiceSettings | None = None, components: Components | None = None
) -> FastAPI:
    settings = settings or ServiceSettings.from_env()
    setup_logging(settings.log_json)
    tracer = setup_tracing(settings.trace_exporter, settings.service_name)
    metrics = Metrics()
    state: dict[str, Any] = {"components": components, "first_request": True}
    limits = {
        "search": RateLimiter(settings.rate_limit_search_per_min),
        "agent": RateLimiter(
            settings.rate_limit_agent_per_min, burst=settings.rate_limit_agent_burst
        ),
    }
    shared_state = JsonState(settings.agent_counter_uri)
    daily_cap = DailyCap(settings.agent_daily_cap, state=shared_state)
    llm_budget = LlmBudget(
        monthly_usd=settings.llm_budget_usd,
        cost_per_hour=settings.llm_cost_per_hour,
        idle_tail_s=settings.llm_idle_tail_s,
        startup_s=settings.llm_startup_s,
        daily_wakes=settings.llm_daily_wakes,
        state=shared_state,
        warm_s=settings.llm_warm_s,
    )

    @asynccontextmanager
    async def lifespan(_: FastAPI) -> AsyncIterator[None]:
        comp: Components | None = state["components"]
        if comp is None:
            t0 = time.perf_counter()
            comp = build_components(settings)
            comp.startup["build_s"] = round(time.perf_counter() - t0, 2)
            state["components"] = comp
        comp.startup["ready_after_process_start_s"] = round(time.time() - PROCESS_START, 2)
        if comp.llm is not None and hasattr(comp.llm, "on_call"):
            comp.llm.on_call = llm_budget.record
        for phase, value in comp.startup.items():
            if isinstance(value, int | float):
                metrics.startup.labels(phase).set(float(value))
        log.info("service ready", extra={"json_fields": {"event": "startup", **comp.startup}})
        yield

    app = FastAPI(title="vidquery demo", version=__version__, lifespan=lifespan)
    app.state.settings = settings
    app.state.metrics = metrics
    app.state.tracer = tracer
    app.state.limits = limits
    app.state.daily_cap = daily_cap
    app.state.llm_budget = llm_budget
    app.state.service_state = state

    def comps() -> Components:
        comp = state["components"]
        if comp is None:  # pragma: no cover - lifespan always runs first
            raise HTTPException(status.HTTP_503_SERVICE_UNAVAILABLE, "starting")
        return comp

    @app.middleware("http")
    async def observe(
        request: Request, call_next: Callable[[Request], Awaitable[Response]]
    ) -> Response:
        from opentelemetry import propagate

        t0 = time.perf_counter()
        cold = state["first_request"]
        state["first_request"] = False
        route = request.url.path
        for prefix in ("/locate/", "/media/"):
            if route.startswith(prefix):
                route = prefix + "*"
        rid = request.headers.get("x-request-id") or uuid.uuid4().hex[:16]
        length = request.headers.get("content-length")
        if length and length.isdigit() and int(length) > settings.max_body_bytes:
            response: Response = JSONResponse(
                {"detail": f"request body over {settings.max_body_bytes} bytes"}, status_code=413
            )
        else:
            ctx = propagate.extract(dict(request.headers))
            with tracer.start_as_current_span(f"{request.method} {route}", context=ctx) as span:
                span.set_attribute("http.route", route)
                span.set_attribute("vq.cold_start", cold)
                try:
                    response = await call_next(request)
                except Exception:
                    log.exception("unhandled error")
                    response = JSONResponse({"detail": "internal error"}, status_code=500)
                span.set_attribute("http.status_code", response.status_code)
        latency = time.perf_counter() - t0
        code = str(response.status_code)
        metrics.latency.labels(route, request.method, code).observe(latency)
        metrics.requests.labels(route, request.method, code).inc()
        if response.status_code >= 500:
            metrics.errors.labels(route).inc()
        if response.status_code == 429:
            metrics.rate_limited.labels(route).inc()
        response.headers["x-request-id"] = rid
        response.headers.setdefault("X-Content-Type-Options", "nosniff")
        response.headers.setdefault("Referrer-Policy", "strict-origin-when-cross-origin")
        if route not in ("/health", "/metrics"):
            log.info(
                f"{request.method} {route} {code} {latency * 1000:.0f} ms",
                extra={
                    "json_fields": {
                        "event": "request",
                        "route": route,
                        "status": response.status_code,
                        "latency_ms": round(latency * 1000, 1),
                        "cold_start": cold,
                        "request_id": rid,
                        "httpRequest": {
                            "requestMethod": request.method,
                            "requestUrl": str(request.url.path),
                            "status": response.status_code,
                            "latency": f"{latency:.3f}s",
                            "userAgent": request.headers.get("user-agent", ""),
                        },
                    }
                },
            )
        return response

    def limited(kind: str, request: Request) -> None:
        ip = client_ip(
            request.headers.get("x-forwarded-for"), request.client.host if request.client else None
        )
        wait = limits[kind].check(ip)
        if wait > 0:
            raise HTTPException(
                status.HTTP_429_TOO_MANY_REQUESTS,
                f"rate limit: try again in {wait:.0f} s",
                headers={"Retry-After": str(max(1, int(wait + 0.5)))},
            )

    @app.get("/", response_class=HTMLResponse)
    def index() -> HTMLResponse:
        from importlib import resources

        page = resources.files("vidquery.service").joinpath("static/index.html").read_text()
        return HTMLResponse(page, headers={"Cache-Control": "public, max-age=300"})

    @app.get("/health")
    def health() -> dict[str, Any]:
        comp = comps()
        return {
            "status": "ok",
            "version": __version__,
            "videos": len(comp.catalog.videos),
            "startup": comp.startup,
            "llm_configured": bool(settings.llm_url),
            "uptime_s": round(time.time() - PROCESS_START, 1),
        }

    @app.get("/metrics")
    def prometheus() -> Response:
        return Response(generate_latest(metrics.registry), media_type=CONTENT_TYPE_LATEST)

    @app.get("/videos")
    def videos() -> list[dict[str, Any]]:
        cat = comps().catalog
        out = []
        for vid, info in cat.videos.items():
            frames = cat.frames(vid)
            poster = frames[len(frames) // 2][1] if frames else 0
            out.append(
                {
                    **info.public(),
                    "video_url": cat.video_url(vid),
                    "poster_url": cat.thumb_url(vid, poster),
                    "has_geo": vid in cat.geo,
                }
            )
        return out

    @app.get("/search", response_model=SearchResult)
    def search(
        request: Request,
        q: str = Query(..., min_length=1, description="Text query"),
        k: int = Query(10, ge=1, le=50, description="Max segments"),
        video_id: str | None = Query(None),
    ) -> SearchResult:
        limited("search", request)
        if len(q) > settings.max_query_chars:
            raise HTTPException(422, "query too long")
        try:
            return comps().engine.search(q, k, [video_id] if video_id else None, tracer=tracer)
        except KeyError as exc:
            raise HTTPException(status.HTTP_404_NOT_FOUND, str(exc)) from exc

    def geo_entry(video_id: str) -> dict[str, Any]:
        cat = comps().catalog
        if video_id not in cat.videos:
            raise HTTPException(status.HTTP_404_NOT_FOUND, f"Unknown video {video_id!r}")
        if video_id not in cat.geo:
            raise HTTPException(status.HTTP_404_NOT_FOUND, f"No geolocation result for {video_id}")
        return cat.geo[video_id]

    @app.get("/locate/{video_id}")
    def locate(video_id: str) -> dict[str, Any]:
        entry = geo_entry(video_id)
        return {**entry, "map_url": f"/locate/{video_id}/map"}

    @app.get("/locate/{video_id}/map", response_class=HTMLResponse)
    def locate_map(video_id: str) -> HTMLResponse:
        from vidquery.geo.locate import LocateResult
        from vidquery.geo.mapview import render_map_html

        entry = geo_entry(video_id)
        result = LocateResult.model_validate(entry["result"])
        result = result.model_copy(update={"video": video_id})
        return HTMLResponse(render_map_html(result))

    def new_agent() -> Any:
        from vidquery.service.agent import Agent

        comp = comps()
        if comp.llm is None:
            raise HTTPException(status.HTTP_503_SERVICE_UNAVAILABLE, "no llm configured")
        return Agent(
            comp.llm,
            comp.engine,
            comp.catalog,
            comp.frames,
            max_steps=settings.agent_max_steps,
            tracer=tracer,
            metrics=metrics,
        )

    def admit_agent(request: Request) -> None:
        limited("agent", request)
        ok, why = llm_budget.admit()
        if not ok:
            raise HTTPException(status.HTTP_429_TOO_MANY_REQUESTS, why)
        allowed, _ = daily_cap.take()
        if not allowed:
            raise HTTPException(
                status.HTTP_429_TOO_MANY_REQUESTS,
                f"The demo's daily limit of {settings.agent_daily_cap} agent questions is "
                "used up; it resets at 00:00 UTC. Search still works.",
            )

    @app.get("/agent/status")
    def agent_status() -> dict[str, Any]:
        comp = comps()
        llm = comp.llm
        return {
            "configured": llm is not None,
            "model": getattr(llm, "model", None),
            "probably_cold": bool(llm.probably_cold()) if llm is not None else None,
            "daily_cap": settings.agent_daily_cap,
            "max_steps": settings.agent_max_steps,
            "budget": llm_budget.status(),
        }

    @app.post("/agent")
    def agent(req: AgentRequest, request: Request) -> dict[str, Any]:
        agent_obj = new_agent()
        admit_agent(request)
        result = agent_obj.ask(req.question)
        log.info(
            "agent answered",
            extra={
                "json_fields": {
                    "event": "agent",
                    "steps": len(result.steps),
                    "refused": result.refused,
                    "cold_start": result.cold_start,
                    "total_ms": result.total_ms,
                    "tools": [c.name for s in result.steps for c in s.tool_calls],
                    "error": result.error,
                }
            },
        )
        out: dict[str, Any] = result.model_dump()
        return out

    @app.post("/agent/stream")
    def agent_stream(req: AgentRequest, request: Request) -> StreamingResponse:
        import json as _json
        import queue
        import threading

        agent_obj = new_agent()
        admit_agent(request)
        events: queue.Queue[dict[str, Any] | None] = queue.Queue()

        def run() -> None:
            try:
                agent_obj.ask(req.question, on_event=events.put)
            except Exception:  # pragma: no cover - surfaced to the client as an error event
                log.exception("agent failed")
                events.put({"type": "error", "detail": "agent failed"})
            finally:
                events.put(None)

        threading.Thread(target=run, daemon=True).start()

        def stream() -> Any:
            while True:
                try:
                    ev = events.get(timeout=15)
                except queue.Empty:
                    yield ": keep-alive\n\n"
                    continue
                if ev is None:
                    break
                yield f"data: {_json.dumps(ev, default=str)}\n\n"

        return StreamingResponse(
            stream(),
            media_type="text/event-stream",
            headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
        )

    if not settings.media_base_url:

        @app.get("/media/videos/{name}")
        def media_video(name: str) -> Response:
            vid = name.removesuffix(".mp4")
            cat = comps().catalog
            if vid not in cat.videos:
                raise HTTPException(status.HTTP_404_NOT_FOUND, "unknown video")
            data = storage.read_bytes(cat.video_bytes_uri(vid))
            return Response(data, media_type="video/mp4")

        @app.get("/media/thumbs/{video_id}/{name}")
        def media_thumb(video_id: str, name: str) -> Response:
            cat = comps().catalog
            if video_id not in cat.videos or not name.endswith(".jpg"):
                raise HTTPException(status.HTTP_404_NOT_FOUND, "unknown thumbnail")
            data = cat.thumb_bytes(video_id, int(name.removesuffix(".jpg")))
            if data is None:
                raise HTTPException(status.HTTP_404_NOT_FOUND, "unknown thumbnail")
            return Response(data, media_type=mimetypes.types_map[".jpg"])

    return app


def __getattr__(name: str) -> Any:
    # `uvicorn vidquery.service.app:app` builds the app from the environment on first access.
    if name == "app":
        return create_app()
    raise AttributeError(name)
