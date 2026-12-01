"""FastAPI surface: sampling API plus a single-page operator UI."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

from fastapi import FastAPI, Request
from fastapi.responses import FileResponse, JSONResponse
from pydantic import BaseModel, Field, field_validator

from . import engine
from .store import RunState, Store, StoreError

BASE_DIR = Path(__file__).resolve().parent
STATIC_DIR = BASE_DIR / "static"
DB_PATH = os.environ.get("GSB_DB_PATH", str(BASE_DIR.parent / "data" / "scheduler.db"))


class CreateRun(BaseModel):
    total_samples: int = Field(ge=1, le=50_000_000)
    seed: int = Field(ge=0, le=2**63 - 1)
    global_batch: int = Field(ge=1, le=65_536)
    process_count: int = Field(ge=1, le=1_024)

    @field_validator("process_count")
    @classmethod
    def _divides(cls, value: int, info) -> int:
        global_batch = info.data.get("global_batch")
        if global_batch and global_batch % value != 0:
            raise ValueError(
                f"process_count {value} must divide global_batch {global_batch}"
            )
        return value


class SwitchProcess(BaseModel):
    process_count: int = Field(ge=1, le=1_024)
    generation: int = Field(ge=1)
    round_no: int | None = None


class NextRound(BaseModel):
    generation: int | None = Field(default=None, ge=1)
    round_no: int | None = Field(default=None, ge=0)


class ConfirmStep(BaseModel):
    generation: int = Field(ge=1)
    process_count: int = Field(ge=1)
    round_no: int | None = Field(default=None, ge=0)
    step: int = Field(ge=0)
    rank: int = Field(ge=0)
    samples: list[int | None] | None = None


def create_app(db_path: str | None = None, store: Store | None = None) -> FastAPI:
    app = FastAPI(
        title="GradientSync Sampler",
        description="Reshard-aware sample scheduler for multi-GPU training rounds.",
        version="1.0.0",
    )
    store = store or Store(db_path or DB_PATH)
    app.state.store = store

    @app.exception_handler(StoreError)
    async def _store_error(_: Request, exc: StoreError) -> JSONResponse:
        return JSONResponse(
            status_code=exc.status,
            content={"error": str(exc), "reason": exc.reason},
        )

    # ------------------------------------------------------------- serializers
    def _plan_from(rnd, process_count: int, start: int, count: int) -> list[dict]:
        """Build a plan by decoding only the slots it needs.

        A round can hold tens of millions of ids; decoding the whole blob just
        to slice a few batches made every preview and plan needlessly slow.
        """
        lo = start * rnd.global_batch
        hi = min(rnd.total_samples, (start + count) * rnd.global_batch)
        window = engine.decode_range(rnd.order_blob, lo, max(0, hi - lo))

        def slot_at(offset: int) -> int | None:
            # Offsets outside the round are tail padding for the last batch.
            index = offset - lo
            if index < 0 or index >= len(window):
                return None
            return window[index]

        return engine.build_plan_from(
            rnd.total_samples,
            slot_at,
            rnd.global_batch,
            process_count,
            start,
            count,
            rnd.confirmed_steps,
        )

    def _run_payload(state: RunState) -> dict[str, Any]:
        """Serialise one run from a single committed snapshot.

        ``round``, ``generation``, ``process_count``, ``confirmed_steps`` and
        the order/preview are all taken from ``state`` so a concurrent switch
        or round change can never be half-mixed into the payload.
        """
        run, rnd = state.run, state.round
        steps = engine.steps_for(rnd.total_samples, rnd.global_batch)
        width = rnd.global_batch // run.process_count
        nxt = rnd.confirmed_steps
        preview = None
        if nxt < steps:
            preview = _plan_from(rnd, run.process_count, nxt, 1)[0]
        return {
            "run_id": run.id,
            "total_samples": run.total_samples,
            "seed": run.seed,
            "global_batch": run.global_batch,
            "process_count": run.process_count,
            "generation": run.generation,
            "current_round": run.current_round,
            "round_no": rnd.round_no,
            "round_seed": rnd.seed,
            "order_digest": rnd.order_digest,
            "steps_total": steps,
            "confirmed_steps": rnd.confirmed_steps,
            "next_step": None if nxt >= steps else nxt,
            "progress": round(rnd.confirmed_steps / steps, 4) if steps else 0.0,
            "rank_batch_size": width,
            "total_padding": engine.total_padding(rnd.total_samples, rnd.global_batch),
            "valid_process_counts": engine.valid_process_counts(rnd.global_batch),
            "next_preview": preview,
            "round_complete": nxt >= steps,
        }

    def _plan_payload(state: RunState, start: int, count: int) -> dict[str, Any]:
        """Per-rank plan for one snapshot; the plan carries its own identity."""
        run, rnd = state.run, state.round
        steps = engine.steps_for(rnd.total_samples, rnd.global_batch)
        return {
            "run_id": run.id,
            "round_no": rnd.round_no,
            "generation": run.generation,
            "process_count": run.process_count,
            "global_batch": rnd.global_batch,
            "order_digest": rnd.order_digest,
            "steps_total": steps,
            "confirmed_steps": rnd.confirmed_steps,
            "rank_batch_size": rnd.global_batch // run.process_count,
            "steps": _plan_from(rnd, run.process_count, start, count),
        }

    # ------------------------------------------------------------------ routes
    @app.get("/api/health")
    def health() -> dict[str, str]:
        return {"status": "ok"}

    @app.get("/api/process-counts")
    def process_counts(global_batch: int) -> dict[str, Any]:
        if global_batch < 1:
            raise StoreError("global_batch must be >= 1", 422, "invalid_request")
        return {
            "global_batch": global_batch,
            "process_counts": engine.valid_process_counts(global_batch),
        }

    @app.post("/api/runs", status_code=201)
    def create_run(body: CreateRun) -> dict[str, Any]:
        run = store.create_run(
            total_samples=body.total_samples,
            seed=body.seed,
            global_batch=body.global_batch,
            process_count=body.process_count,
        )
        return _run_payload(store.get_state(run.id))

    @app.get("/api/runs")
    def list_runs() -> dict[str, Any]:
        return {"runs": [_run_payload(state) for state in store.list_states()]}

    @app.get("/api/runs/{run_id}")
    def get_run(run_id: str) -> dict[str, Any]:
        return _run_payload(store.get_state(run_id))

    @app.get("/api/runs/{run_id}/plan")
    def get_plan(
        run_id: str,
        start_step: int | None = None,
        num_steps: int = 2,
        generation: int | None = None,
        process_count: int | None = None,
        round_no: int | None = None,
    ) -> dict[str, Any]:
        state = store.get_state(run_id, round_no)
        # A caller may pin the group it is planning for (the UI does); a plan
        # for an outdated group is refused instead of silently re-cut.
        if generation is not None and generation != state.run.generation:
            raise StoreError(
                f"stale generation {generation}; current is {state.run.generation}",
                409,
                "stale_generation",
            )
        if process_count is not None and process_count != state.run.process_count:
            raise StoreError(
                f"process_count {process_count} does not match the active group "
                f"({state.run.process_count})",
                409,
                "stale_process_count",
            )
        start = state.round.confirmed_steps if start_step is None else max(0, start_step)
        count = max(1, min(num_steps, 32))
        return _plan_payload(state, start, count)

    @app.get("/api/runs/{run_id}/order")
    def get_order(run_id: str, offset: int = 0, limit: int = 64) -> dict[str, Any]:
        """Full shuffled order, paginated. Each id appears exactly once."""
        state = store.get_state(run_id)
        offset = max(0, offset)
        limit = max(1, min(limit, 4096))
        return {
            "run_id": run_id,
            "round_no": state.round.round_no,
            "size": state.round.total_samples,
            "order_digest": state.round.order_digest,
            "offset": offset,
            "samples": engine.decode_range(state.round.order_blob, offset, limit),
            "next_offset": (
                offset + limit if offset + limit < state.round.total_samples else None
            ),
            "process_count": state.run.process_count,
            "generation": state.run.generation,
        }

    @app.post("/api/runs/{run_id}/switch")
    def switch(run_id: str, body: SwitchProcess) -> dict[str, Any]:
        store.switch_process_count(
            run_id, body.process_count, body.generation, body.round_no
        )
        return _run_payload(store.get_state(run_id))

    @app.post("/api/runs/{run_id}/confirm")
    def confirm(run_id: str, body: ConfirmStep) -> dict[str, Any]:
        result = store.confirm_step(
            run_id=run_id,
            generation=body.generation,
            process_count=body.process_count,
            round_no=body.round_no,
            step=body.step,
            rank=body.rank,
            samples=body.samples,
        )
        result["run"] = _run_payload(store.get_state(run_id))
        return result

    @app.post("/api/runs/{run_id}/next-round")
    def next_round(run_id: str, body: NextRound | None = None) -> dict[str, Any]:
        body = body or NextRound()
        store.start_next_round(run_id, body.generation, body.round_no)
        return _run_payload(store.get_state(run_id))

    @app.post("/api/runs/{run_id}/reset")
    def reset(run_id: str) -> dict[str, Any]:
        store.reset_run(run_id)
        return _run_payload(store.get_state(run_id))

    # --------------------------------------------------------------------- ui
    @app.get("/", include_in_schema=False)
    def index() -> FileResponse:
        return FileResponse(STATIC_DIR / "index.html")

    return app


app = create_app()
