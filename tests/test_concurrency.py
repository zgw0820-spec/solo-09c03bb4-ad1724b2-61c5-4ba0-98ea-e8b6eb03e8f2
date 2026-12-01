"""Concurrency tests against a real uvicorn server.

These cover the race reports directly:

* a plan/preview response must never mix an old generation with a new round;
* a slow plan generation must not block switching or moving to the next round;
* late confirmations built from an old plan must not advance a new one.
"""

from __future__ import annotations

import socket
import threading
import time

import httpx
import pytest
import uvicorn

from app import engine
from app.main import create_app


def _free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


@pytest.fixture()
def server(tmp_path):
    app = create_app(str(tmp_path / "live.db"))
    port = _free_port()
    config = uvicorn.Config(
        app, host="127.0.0.1", port=port, log_level="error", lifespan="off"
    )
    srv = uvicorn.Server(config)
    thread = threading.Thread(target=srv.run, daemon=True)
    thread.start()
    base = f"http://127.0.0.1:{port}"
    deadline = time.time() + 10
    while time.time() < deadline:
        try:
            if httpx.get(base + "/api/health", timeout=0.5).status_code == 200:
                break
        except httpx.HTTPError:
            time.sleep(0.05)
    else:  # pragma: no cover - startup failure
        raise RuntimeError("server did not start")
    yield base
    srv.should_exit = True
    thread.join(timeout=10)


def _create(base: str, total=64, gb=16, pc=2) -> dict:
    r = httpx.post(
        base + "/api/runs",
        json={"total_samples": total, "seed": 7, "global_batch": gb, "process_count": pc},
        timeout=10,
    )
    assert r.status_code == 201, r.text
    return r.json()


def _confirm_all(base, rid, run, step=None, pc=None, gen=None):
    step = run["next_step"] if step is None else step
    pc = run["process_count"] if pc is None else pc
    gen = run["generation"] if gen is None else gen
    for rank in range(pc):
        httpx.post(
            f"{base}/api/runs/{rid}/confirm",
            json={
                "generation": gen,
                "process_count": pc,
                "round_no": run["current_round"],
                "step": step,
                "rank": rank,
            },
            timeout=10,
        )


def _assert_plan_self_consistent(plan: dict) -> None:
    """Every plan response must describe exactly one committed state."""
    assert plan["rank_batch_size"] * plan["process_count"] == plan["global_batch"]
    for step in plan["steps"]:
        assert len(step["ranks"]) == plan["process_count"]
        flat = [v for rk in step["ranks"] for v in rk["samples"]]
        assert len(flat) == plan["global_batch"]
        assert [rk["rank"] for rk in step["ranks"]] == list(
            range(plan["process_count"])
        )
        assert step["confirmed"] == (step["step"] < plan["confirmed_steps"])


def test_plan_stays_consistent_while_switching(server):
    base = server
    run = _create(base, total=4096, gb=64, pc=2)
    rid = run["run_id"]
    stop = threading.Event()
    errors: list[str] = []

    def switcher():
        gen = run["generation"]
        pc = 2
        while not stop.is_set():
            pc = 8 if pc == 2 else 2
            res = httpx.post(
                f"{base}/api/runs/{rid}/switch",
                json={"process_count": pc, "generation": gen},
                timeout=10,
            )
            if res.status_code == 200:
                gen = res.json()["generation"]
            elif res.status_code != 409:
                errors.append(f"switch {res.status_code}: {res.text}")
                return

    def planner():
        while not stop.is_set():
            res = httpx.get(
                f"{base}/api/runs/{rid}/plan?start_step=0&num_steps=4", timeout=10
            )
            if res.status_code != 200:
                errors.append(f"plan {res.status_code}: {res.text}")
                return
            try:
                _assert_plan_self_consistent(res.json())
            except AssertionError as exc:  # pragma: no cover - failure path
                errors.append(f"inconsistent plan: {exc}")
                return

    threads = [threading.Thread(target=switcher), threading.Thread(target=planner)]
    readers = [threading.Thread(target=planner) for _ in range(3)]
    for t in threads + readers:
        t.start()
    time.sleep(2.0)
    stop.set()
    for t in threads + readers:
        t.join(timeout=10)
    assert not errors, errors[:3]


def test_slow_plan_does_not_block_switch_or_next_round(server, monkeypatch):
    base = server
    run = _create(base, total=8, gb=4, pc=2)
    rid = run["run_id"]
    for step in range(run["steps_total"]):
        _confirm_all(base, rid, run, step)
    run = httpx.get(f"{base}/api/runs/{rid}", timeout=10).json()
    assert run["round_complete"] is True

    real_build = engine.build_plan_from
    gate = threading.Event()
    entered = threading.Event()
    first = threading.Lock()
    blocked_once = False

    def slow_build(*args, **kwargs):
        nonlocal blocked_once
        with first:
            should_block = not blocked_once
            blocked_once = True
        if should_block:
            entered.set()
            gate.wait(timeout=10)
        return real_build(*args, **kwargs)

    monkeypatch.setattr(engine, "build_plan_from", slow_build)

    plan_result: dict = {}

    def slow_plan():
        # The plan request is the one that gets stuck; every later caller
        # (including next-round's response preview) must not wait for it.
        plan_result["res"] = httpx.get(
            f"{base}/api/runs/{rid}/plan?start_step=0&num_steps=1", timeout=15
        )

    t = threading.Thread(target=slow_plan)
    t.start()
    assert entered.wait(timeout=10), "slow plan never entered build_plan_from"

    t0 = time.monotonic()
    nxt = httpx.post(f"{base}/api/runs/{rid}/next-round", timeout=10)
    elapsed = time.monotonic() - t0
    assert nxt.status_code == 200, nxt.text
    assert elapsed < 2.0, f"next-round blocked for {elapsed:.2f}s behind a slow plan"
    assert nxt.json()["current_round"] == 1

    switch = httpx.post(
        f"{base}/api/runs/{rid}/switch",
        json={"process_count": 4, "generation": nxt.json()["generation"]},
        timeout=10,
    )
    assert switch.status_code == 200, switch.text

    gate.set()
    t.join(timeout=15)
    plan = plan_result["res"]
    assert plan.status_code == 200, plan.text
    _assert_plan_self_consistent(plan.json())


def test_slow_next_round_generation_does_not_block_switch(server, monkeypatch):
    """Generating the next permutation must not hold the write lock."""
    base = server
    run = _create(base, total=8, gb=4, pc=2)
    rid = run["run_id"]
    for step in range(run["steps_total"]):
        _confirm_all(base, rid, run, step)

    real_generate = engine.generate_order
    gate = threading.Event()
    entered = threading.Event()
    state = {"blocked": False}
    lock = threading.Lock()

    def slow_generate(*args, **kwargs):
        with lock:
            should_block = not state["blocked"]
            state["blocked"] = True
        if should_block:
            entered.set()
            gate.wait(timeout=10)
        return real_generate(*args, **kwargs)

    monkeypatch.setattr(engine, "generate_order", slow_generate)

    result: dict = {}

    def next_round():
        result["res"] = httpx.post(f"{base}/api/runs/{rid}/next-round", timeout=15)

    t = threading.Thread(target=next_round)
    t.start()
    assert entered.wait(timeout=10), "next-round never started generating"

    t0 = time.monotonic()
    switched = httpx.post(
        f"{base}/api/runs/{rid}/switch",
        json={"process_count": 4, "generation": run["generation"], "round_no": 0},
        timeout=10,
    )
    elapsed = time.monotonic() - t0
    assert switched.status_code == 200, switched.text
    assert elapsed < 2.0, f"switch blocked for {elapsed:.2f}s behind generation"

    gate.set()
    t.join(timeout=15)
    # The pending next-round predates the switch, so it must not silently
    # commit onto the new generation; it either lands first or is rejected.
    assert result["res"].status_code in (200, 409), result["res"].text
    if result["res"].status_code == 409:
        assert result["res"].json()["reason"] == "stale_generation"
    after = httpx.get(f"{base}/api/runs/{rid}", timeout=10).json()
    assert after["process_count"] == 4


def test_late_plan_cannot_overwrite_new_assignment(server):
    base = server
    run = _create(base, total=64, gb=16, pc=2)
    rid = run["run_id"]
    old_plan = httpx.get(
        f"{base}/api/runs/{rid}/plan?start_step=0&num_steps=1"
        f"&generation={run['generation']}&process_count={run['process_count']}"
        f"&round_no={run['current_round']}",
        timeout=10,
    ).json()

    # Switch to 4 processes while the old 2-rank table is still on screen.
    switched = httpx.post(
        f"{base}/api/runs/{rid}/switch",
        json={"process_count": 4, "generation": run["generation"], "round_no": 0},
        timeout=10,
    )
    assert switched.status_code == 200

    # The operator confirms the old table's shards: none may be accepted.
    for rk in old_plan["steps"][0]["ranks"]:
        res = httpx.post(
            f"{base}/api/runs/{rid}/confirm",
            json={
                "generation": old_plan["generation"],
                "process_count": old_plan["process_count"],
                "round_no": old_plan["round_no"],
                "step": 0,
                "rank": rk["rank"],
                "samples": rk["samples"],
            },
            timeout=10,
        )
        assert res.status_code == 409, res.text

    after = httpx.get(f"{base}/api/runs/{rid}", timeout=10).json()
    assert after["confirmed_steps"] == 0
    assert after["generation"] == switched.json()["generation"]
    assert after["process_count"] == 4

    # And the current plan is cut for the new group all the way through.
    current = httpx.get(
        f"{base}/api/runs/{rid}/plan?start_step=0&num_steps=1&generation=2&process_count=4",
        timeout=10,
    ).json()
    _assert_plan_self_consistent(current)
    assert [len(rk["samples"]) for rk in current["steps"][0]["ranks"]] == [4, 4, 4, 4]


def test_concurrent_confirms_advance_exactly_once(server):
    base = server
    run = _create(base, total=64, gb=16, pc=4)
    rid = run["run_id"]
    results: list[int] = []
    lock = threading.Lock()

    def confirm(rank: int):
        res = httpx.post(
            f"{base}/api/runs/{rid}/confirm",
            json={
                "generation": run["generation"],
                "process_count": 4,
                "round_no": run["current_round"],
                "step": 0,
                "rank": rank,
            },
            timeout=10,
        )
        with lock:
            results.append(res.status_code)

    threads = [threading.Thread(target=confirm, args=(rank,)) for rank in range(4)]
    for t in threads:
        t.start()
    for t in threads:
        t.join(timeout=10)
    assert results == [200] * 4
    after = httpx.get(f"{base}/api/runs/{rid}", timeout=10).json()
    assert after["confirmed_steps"] == 1
