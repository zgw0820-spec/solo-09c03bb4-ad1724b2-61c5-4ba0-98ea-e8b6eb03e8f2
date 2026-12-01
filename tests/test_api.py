"""API-level tests covering the reshard/resume contract."""

import pytest
from fastapi.testclient import TestClient

from app.main import create_app


@pytest.fixture()
def client(tmp_path):
    app = create_app(str(tmp_path / "test.db"))
    with TestClient(app) as c:
        yield c


def make_run(client, total=53, seed=20261201, gb=8, pc=2):
    res = client.post(
        "/api/runs",
        json={
            "total_samples": total,
            "seed": seed,
            "global_batch": gb,
            "process_count": pc,
        },
    )
    assert res.status_code == 201, res.text
    return res.json()


def confirm_all(client, run, step, pc=None, gen=None):
    pc = run["process_count"] if pc is None else pc
    gen = run["generation"] if gen is None else gen
    out = []
    for rank in range(pc):
        res = client.post(
            f"/api/runs/{run['run_id']}/confirm",
            json={
                "generation": gen,
                "process_count": pc,
                "step": step,
                "rank": rank,
            },
        )
        out.append(res)
    return out


def test_create_run_and_plan_shape(client):
    run = make_run(client)
    assert run["steps_total"] == 7
    assert run["confirmed_steps"] == 0
    assert run["rank_batch_size"] == 4
    assert run["total_padding"] == 3

    plan = client.get(f"/api/runs/{run['run_id']}/plan?num_steps=7").json()
    assert len(plan["steps"]) == 7
    last = plan["steps"][-1]
    assert last["padding_slots"] == 3
    # padding appears only in the final rank(s)
    flat = [v for r in last["ranks"] for v in r["samples"]]
    assert flat.count(None) == 3
    assert flat[-3:] == [None, None, None]


def test_process_count_must_divide_global_batch(client):
    res = client.post(
        "/api/runs",
        json={"total_samples": 10, "seed": 1, "global_batch": 8, "process_count": 3},
    )
    assert res.status_code == 422


def test_progress_advances_only_after_every_rank(client):
    run = make_run(client)
    rid = run["run_id"]
    body = {"generation": 1, "process_count": 2, "step": 0, "rank": 0}
    res = client.post(f"/api/runs/{rid}/confirm", json=body).json()
    assert res["status"] == "partial"
    assert res["missing_ranks"] == [1]
    assert res["confirmed_steps"] == 0

    res = client.post(
        f"/api/runs/{rid}/confirm",
        json={"generation": 1, "process_count": 2, "step": 0, "rank": 1},
    ).json()
    assert res["status"] == "advanced"
    assert res["confirmed_steps"] == 1
    assert client.get(f"/api/runs/{rid}").json()["confirmed_steps"] == 1


def test_out_of_order_confirmation_rejected(client):
    run = make_run(client)
    rid = run["run_id"]
    res = client.post(
        f"/api/runs/{rid}/confirm",
        json={"generation": 1, "process_count": 2, "step": 2, "rank": 0},
    )
    assert res.status_code == 409
    assert res.json()["reason"] == "out_of_order"
    assert client.get(f"/api/runs/{rid}").json()["confirmed_steps"] == 0


def test_sample_mismatch_rejected(client):
    run = make_run(client)
    rid = run["run_id"]
    res = client.post(
        f"/api/runs/{rid}/confirm",
        json={
            "generation": 1,
            "process_count": 2,
            "step": 0,
            "rank": 0,
            "samples": [999, 998, 997, 996],
        },
    )
    assert res.status_code == 409
    assert res.json()["reason"] == "sample_mismatch"


def test_switch_preserves_progress_and_order(client):
    run = make_run(client)
    rid = run["run_id"]
    confirm_all(client, run, 0)
    order_before = client.get(f"/api/runs/{rid}/order?limit=100").json()

    res = client.post(
        f"/api/runs/{rid}/switch", json={"process_count": 4, "generation": 1}
    )
    assert res.status_code == 200, res.text
    switched = res.json()
    assert switched["process_count"] == 4
    assert switched["generation"] == 2
    assert switched["confirmed_steps"] == 1
    assert switched["next_step"] == 1
    assert switched["rank_batch_size"] == 2
    assert switched["order_digest"] == order_before["order_digest"]

    # The very next batch resumes at step 1 and is re-cut for 4 ranks.
    plan = client.get(f"/api/runs/{rid}/plan?start_step=1&num_steps=1").json()
    assert plan["steps"][0]["step"] == 1
    assert [len(r["samples"]) for r in plan["steps"][0]["ranks"]] == [2, 2, 2, 2]


def test_stale_generation_ack_rejected_progress_unchanged(client):
    run = make_run(client)
    rid = run["run_id"]
    confirm_all(client, run, 0)  # gen 1 progress = 1
    client.post(f"/api/runs/{rid}/switch", json={"process_count": 4, "generation": 1})

    # Late ack from the replaced 2-process group, targeting the now-current step.
    res = client.post(
        f"/api/runs/{rid}/confirm",
        json={"generation": 1, "process_count": 2, "step": 1, "rank": 0},
    )
    assert res.status_code == 409
    assert res.json()["reason"] == "stale_generation"
    after = client.get(f"/api/runs/{rid}").json()
    assert after["confirmed_steps"] == 1
    assert after["generation"] == 2


def test_stale_ack_for_already_confirmed_step_also_rejected(client):
    run = make_run(client)
    rid = run["run_id"]
    confirm_all(client, run, 0)
    client.post(f"/api/runs/{rid}/switch", json={"process_count": 4, "generation": 1})
    res = client.post(
        f"/api/runs/{rid}/confirm",
        json={"generation": 1, "process_count": 4, "step": 0, "rank": 0},
    )
    assert res.status_code == 409
    assert res.json()["reason"] == "stale_generation"


def test_switch_rejects_bad_process_count(client):
    run = make_run(client)
    res = client.post(
        f"/api/runs/{run['run_id']}/switch",
        json={"process_count": 3, "generation": 1},
    )
    assert res.status_code == 422


def test_switch_with_stale_expected_generation_rejected(client):
    run = make_run(client)
    rid = run["run_id"]
    client.post(f"/api/runs/{rid}/switch", json={"process_count": 4, "generation": 1})
    res = client.post(
        f"/api/runs/{rid}/switch", json={"process_count": 2, "generation": 1}
    )
    assert res.status_code == 409
    assert res.json()["reason"] == "stale_generation"


def test_full_round_then_next_round(client):
    run = make_run(client, total=10, gb=4, pc=2)
    rid = run["run_id"]
    for step in range(run["steps_total"]):
        confirm_all(client, run, step)
    done = client.get(f"/api/runs/{rid}").json()
    assert done["confirmed_steps"] == done["steps_total"]
    assert done["round_complete"] is True
    assert done["next_step"] is None

    nxt = client.post(f"/api/runs/{rid}/next-round").json()
    assert nxt["current_round"] == 1
    assert nxt["confirmed_steps"] == 0
    assert nxt["generation"] == 2
    assert nxt["order_digest"] != done["order_digest"]


def test_next_round_blocked_until_complete(client):
    run = make_run(client)
    res = client.post(f"/api/runs/{run['run_id']}/next-round")
    assert res.status_code == 409
    assert res.json()["reason"] == "round_incomplete"


def test_switching_mid_round_reproduces_identical_global_slots(client):
    """Switch 2 -> 4 -> 2 after step 0 and verify step 1 slots are unchanged."""
    run = make_run(client, total=64, gb=16, pc=2)
    rid = run["run_id"]
    before = client.get(f"/api/runs/{rid}/plan?start_step=1&num_steps=1").json()
    before_flat = [v for r in before["steps"][0]["ranks"] for v in r["samples"]]

    client.post(f"/api/runs/{rid}/switch", json={"process_count": 4, "generation": 1})
    mid = client.get(f"/api/runs/{rid}/plan?start_step=1&num_steps=1").json()
    mid_flat = [v for r in mid["steps"][0]["ranks"] for v in r["samples"]]
    client.post(f"/api/runs/{rid}/switch", json={"process_count": 2, "generation": 2})
    after = client.get(f"/api/runs/{rid}/plan?start_step=1&num_steps=1").json()
    after_flat = [v for r in after["steps"][0]["ranks"] for v in r["samples"]]

    assert before_flat == mid_flat == after_flat


def test_order_contains_every_id_exactly_once_via_api(client):
    run = make_run(client, total=333, gb=16, pc=4)
    seen = []
    offset = 0
    while offset is not None:
        page = client.get(
            f"/api/runs/{run['run_id']}/order?offset={offset}&limit=100"
        ).json()
        seen.extend(page["samples"])
        offset = page["next_offset"]
    assert sorted(seen) == list(range(333))


def test_health(client):
    assert client.get("/api/health").json() == {"status": "ok"}


# ---------------------------------------------------------------------------
# snapshot / late-plan regressions
# ---------------------------------------------------------------------------

def test_plan_is_pinned_to_the_group_it_was_requested_for(client):
    run = make_run(client)
    rid = run["run_id"]
    first = client.get(
        f"/api/runs/{rid}/plan?start_step=0&num_steps=1"
        f"&generation={run['generation']}&process_count={run['process_count']}"
        f"&round_no={run['current_round']}"
    )
    assert first.status_code == 200, first.text
    body = first.json()
    assert body["round_no"] == run["current_round"]
    assert body["generation"] == run["generation"]
    assert body["process_count"] == run["process_count"]
    assert len(body["steps"][0]["ranks"]) == run["process_count"]
    assert body["order_digest"] == run["order_digest"]

    # Switch to 4 processes; the old plan identity is now stale.
    switched = client.post(
        f"/api/runs/{rid}/switch", json={"process_count": 4, "generation": 1}
    ).json()

    stale = client.get(
        f"/api/runs/{rid}/plan?start_step=0&num_steps=1"
        f"&generation={run['generation']}&process_count={run['process_count']}"
    )
    assert stale.status_code == 409
    assert stale.json()["reason"] == "stale_generation"

    stale_pc = client.get(
        f"/api/runs/{rid}/plan?start_step=0&num_steps=1"
        f"&generation={switched['generation']}&process_count={run['process_count']}"
    )
    assert stale_pc.status_code == 409
    assert stale_pc.json()["reason"] == "stale_process_count"


def test_confirm_confirmed_against_old_prefetched_shard_is_rejected(client):
    """Prefetch with 2 ranks, switch to 4, then replay the 2-rank shards."""
    run = make_run(client)
    rid = run["run_id"]
    prefetched = client.get(
        f"/api/runs/{rid}/plan?start_step=0&num_steps=1"
        f"&generation={run['generation']}&process_count={run['process_count']}"
        f"&round_no={run['current_round']}"
    ).json()["steps"][0]
    old_ranks = [rk["samples"] for rk in prefetched["ranks"]]

    switched = client.post(
        f"/api/runs/{rid}/switch", json={"process_count": 4, "generation": 1}
    ).json()
    assert switched["generation"] == 2

    # The operator clicks "confirm current batch" with the old table still up.
    for rank, samples in enumerate(old_ranks):
        res = client.post(
            f"/api/runs/{rid}/confirm",
            json={
                "generation": run["generation"],
                "process_count": run["process_count"],
                "round_no": run["current_round"],
                "step": 0,
                "rank": rank,
                "samples": samples,
            },
        )
        assert res.status_code == 409
        assert res.json()["reason"] == "stale_generation"

    after = client.get(f"/api/runs/{rid}").json()
    assert after["confirmed_steps"] == 0
    assert after["generation"] == 2
    assert after["process_count"] == 4


def test_confirm_pinned_to_old_round_is_rejected(client):
    run = make_run(client, total=8, gb=4, pc=2)
    rid = run["run_id"]
    prefetched = client.get(
        f"/api/runs/{rid}/plan?start_step=0&num_steps=1"
        f"&round_no={run['current_round']}"
    ).json()["steps"][0]

    for step in range(run["steps_total"]):
        for rank in range(2):
            client.post(
                f"/api/runs/{rid}/confirm",
                json={
                    "generation": 1,
                    "process_count": 2,
                    "round_no": 0,
                    "step": step,
                    "rank": rank,
                },
            )
    moved = client.post(f"/api/runs/{rid}/next-round").json()
    assert moved["current_round"] == 1

    # A late confirmation from the finished round, even with the new
    # generation number, must not poke the new round's shards.
    res = client.post(
        f"/api/runs/{rid}/confirm",
        json={
            "generation": moved["generation"],
            "process_count": moved["process_count"],
            "round_no": 0,
            "step": 0,
            "rank": 0,
            "samples": prefetched["ranks"][0]["samples"],
        },
    )
    assert res.status_code == 409
    assert res.json()["reason"] == "stale_round"
    assert client.get(f"/api/runs/{rid}").json()["confirmed_steps"] == 0


def test_plan_for_non_current_round_rejected(client):
    run = make_run(client, total=8, gb=4, pc=2)
    rid = run["run_id"]
    for step in range(run["steps_total"]):
        for rank in range(2):
            client.post(
                f"/api/runs/{rid}/confirm",
                json={"generation": 1, "process_count": 2, "step": step, "rank": rank},
            )
    client.post(f"/api/runs/{rid}/next-round")
    res = client.get(f"/api/runs/{rid}/plan?round_no=0")
    assert res.status_code == 409
    assert res.json()["reason"] == "stale_round"


def test_switch_pinned_to_old_round_is_rejected(client):
    run = make_run(client, total=8, gb=4, pc=2)
    rid = run["run_id"]
    for step in range(run["steps_total"]):
        for rank in range(2):
            client.post(
                f"/api/runs/{rid}/confirm",
                json={"generation": 1, "process_count": 2, "step": step, "rank": rank},
            )
    moved = client.post(f"/api/runs/{rid}/next-round").json()
    res = client.post(
        f"/api/runs/{rid}/switch",
        json={
            "process_count": 4,
            "generation": moved["generation"],
            "round_no": 0,
        },
    )
    assert res.status_code == 409
    assert res.json()["reason"] == "stale_round"
    after = client.get(f"/api/runs/{rid}").json()
    assert after["current_round"] == 1
    assert after["process_count"] == 2


def test_next_round_rejects_stale_generation(client):
    run = make_run(client, total=8, gb=4, pc=2)
    rid = run["run_id"]
    for step in range(run["steps_total"]):
        for rank in range(2):
            client.post(
                f"/api/runs/{rid}/confirm",
                json={"generation": 1, "process_count": 2, "step": step, "rank": rank},
            )
    client.post(f"/api/runs/{rid}/switch", json={"process_count": 4, "generation": 1})
    res = client.post(f"/api/runs/{rid}/next-round", json={"generation": 1})
    assert res.status_code == 409
    assert res.json()["reason"] == "stale_generation"
    assert client.get(f"/api/runs/{rid}").json()["current_round"] == 0


def test_run_payload_fields_come_from_one_snapshot(client):
    run = make_run(client)
    rid = run["run_id"]
    body = client.get(f"/api/runs/{rid}").json()
    assert body["round_no"] == body["current_round"]
    preview = body["next_preview"]
    assert len(preview["ranks"]) == body["process_count"]
    assert body["rank_batch_size"] == body["global_batch"] // body["process_count"]
    assert preview["step"] == body["confirmed_steps"]


def test_payload_never_mixes_an_old_generation_with_a_new_round(tmp_path, monkeypatch):
    """A round change committed between the run and round reads must not leak
    the new round's samples into a payload labelled with the old round.

    A second Store instance stands in for another worker on the same SQLite
    file (the Docker image runs one worker, but the file is shared).
    """
    from app.store import Store

    db = str(tmp_path / "mix.db")
    writer = Store(db)
    app = create_app(store=Store(db))
    with TestClient(app) as client:
        run = make_run(client, total=8, gb=4, pc=2)
        rid = run["run_id"]
        for step in range(run["steps_total"]):
            confirm_all(client, run, step)

        original_run = Store._run
        fired = {"done": False}

        def hooked_run(self, conn, run_id):
            row = original_run(self, conn, run_id)
            if not fired["done"]:
                fired["done"] = True
                # Commit the next round on a different connection *between*
                # the two reads that make up one payload.
                writer.start_next_round(run_id)
            return row

        monkeypatch.setattr(Store, "_run", hooked_run)
        payload = client.get(f"/api/runs/{rid}").json()
        monkeypatch.undo()

        assert fired["done"] is True
        # Whatever the interleaving, every field describes one state.
        assert payload["round_no"] == payload["current_round"]
        if payload["current_round"] == 0:
            assert payload["generation"] == 1
            assert payload["confirmed_steps"] == run["steps_total"]
        else:  # the write landed before our snapshot was pinned
            assert payload["generation"] == 2
            assert payload["confirmed_steps"] == 0
            assert payload["order_digest"] != run["order_digest"]


def test_plan_never_pairs_an_old_generation_with_the_new_round_samples(
    tmp_path, monkeypatch
):
    """The reported bug: a plan response carrying the old generation but the
    new round's samples, when next-round commits between the reads."""
    from app.store import Store

    db = str(tmp_path / "mixplan.db")
    writer = Store(db)
    app = create_app(store=Store(db))
    with TestClient(app) as client:
        run = make_run(client, total=16, gb=8, pc=2)
        rid = run["run_id"]
        old_order = client.get(f"/api/runs/{rid}/order?limit=50").json()["samples"]
        for step in range(run["steps_total"]):
            confirm_all(client, run, step)

        original_run = Store._run
        fired = {"done": False}

        def hooked_run(self, conn, run_id):
            row = original_run(self, conn, run_id)
            if not fired["done"]:
                fired["done"] = True
                writer.start_next_round(run_id)
            return row

        monkeypatch.setattr(Store, "_run", hooked_run)
        try:
            plan = client.get(
                f"/api/runs/{rid}/plan?start_step=0&num_steps=1"
            ).json()
        finally:
            monkeypatch.undo()

        new_order = client.get(f"/api/runs/{rid}/order?limit=50").json()["samples"]
        samples = [
            v for rk in plan["steps"][0]["ranks"] for v in rk["samples"] if v is not None
        ]
        if plan["generation"] == 1:
            assert samples == old_order[:8], "old generation must serve old-round samples"
            assert plan["round_no"] == 0
        else:
            assert plan["generation"] == 2
            assert plan["round_no"] == 1
            assert samples == new_order[:8]
