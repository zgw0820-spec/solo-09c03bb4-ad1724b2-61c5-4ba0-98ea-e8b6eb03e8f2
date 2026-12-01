# GradientSync Sampler — reshard-aware sample scheduler

A FastAPI service plus a single-page operator console that hands out
per-rank sample ids for multi-GPU training **and keeps the same round's data
flowing after GPUs are added or removed mid-training**.

## What it guarantees

| Requirement | How it is met |
|---|---|
| One shuffled order per round | Seed → one permutation of `0..N-1`, persisted as a blob with a SHA-256 digest. |
| Each id appears exactly once per round | The permutation is sliced into consecutive global batches; padding only fills the tail. |
| Process count must divide the global batch | Validated on create, switch and confirm; the UI only offers divisors. |
| Tail padding never trains | Padding slots are serialised as `null` and flagged in the UI; per-rank `padding_slots` is reported. |
| Progress advances only by whole, in-order steps | `confirmed_steps` moves from `k` to `k+1` only when **every** rank of the current generation has acked step `k`, inside one SQLite transaction. |
| Switch resumes from the first unconfirmed batch | Switching re-shards the same slot sequence for the new rank count; progress and digest are untouched. |
| No regeneration of the whole round on switch | Only `process_count` and `generation` change; `order_blob` is never rewritten. |
| Late acks from old process groups are rejected | Every ack carries `generation`, `process_count` and `round_no`; anything stale gets `409 stale_generation` / `stale_process_count` / `stale_round` and progress is unchanged. |
| One response = one committed state | Run metadata and round data in a payload are read inside a single SQLite snapshot (`Store.get_state`); round, generation, process count, confirmed steps and samples always agree. |
| Plans are pinned, not re-cut silently | `/plan` accepts `generation` / `process_count` / `round_no`; a plan for an outdated group or round is refused with `409` instead of being re-cut for the current one. |
| Late plans cannot overwrite the table | The console tags every rendered plan with its `round / generation / process count` and drops any in-flight response that no longer matches the displayed run state. |
| Slow plan generation never blocks switching | Order generation and plan materialisation happen outside `BEGIN IMMEDIATE`; a switch only writes two columns. |
| A stale plan is surfaced, not resubmitted | On `stale_generation` / `stale_process_count` / `stale_round` / `sample_mismatch` the console marks the table invalid, refreshes it and asks the operator to confirm again. |

## Layout

```
app/
  engine.py     pure permutation / batching / sharding logic
  store.py      SQLite persistence + confirmation state machine
  main.py       FastAPI routes + models
  static/       operator console (index.html)
tests/
  test_engine.py       unit tests
  test_api.py          API contract tests (FastAPI TestClient)
  test_concurrency.py  live-server races (switch vs plan vs next-round)
  demo_flow.py         end-to-end script against a live server
  ui_flow.mjs          headless console test (needs jsdom)
Dockerfile, docker-compose.yml, requirements.txt
```

## Run with Docker Compose

```bash
docker compose up --build
# open http://localhost:8000
```

The SQLite database lives in the `sampler-data` volume (`/data/scheduler.db`),
so runs and progress survive container restarts.

## Run locally

```bash
python3 -m venv .venv && . .venv/bin/activate
pip install -r requirements.txt
uvicorn app.main:app --port 8000
```

## Tests

```bash
python3 -m pytest -q                               # unit + API + live races
python3 tests/demo_flow.py http://127.0.0.1:8000   # needs a running server

# headless console flow (npm i jsdom first, or set GSB_JSDOMPATH to a
# node_modules directory that contains jsdom)
node tests/ui_flow.mjs http://127.0.0.1:8000
```

## Using the console

1. Enter **样本总数**, **种子**, **全局批大小** and pick a **进程数** that divides it.
   Click **创建 / 载入轮次**.
2. The plan table lists, for the next few steps, every rank's slot range and
   sample ids; padding shows as a yellow `补位` chip.
3. **预取下一批** loads the next step's per-rank ids; **确认当前批** submits
   exactly the shards shown in the table, tagged with that table's
   `round / generation / process count`. Progress only moves when the whole
   step is confirmed.
4. Change **进程数** at any time — the switch is immediate, progress is kept,
   and the table is re-cut for the new rank count from the same order.
5. **下一轮** is enabled once every step is confirmed; **重置进度** rewinds the
   demo; **刷新分配表** re-fetches the table from the current server state.
6. If the table is out of date (a switch or round change landed elsewhere),
   confirming returns `409`; the table is marked invalid, refreshed and the
   operator is asked to confirm again. A late prefetch response is discarded
   rather than shown over the newer table.

## Simulating a process-group change from code

```python
# ack step 0 with the 2-process group
POST /api/runs/{id}/confirm {"generation":1,"process_count":2,"round_no":0,"step":0,"rank":0}
POST /api/runs/{id}/confirm {"generation":1,"process_count":2,"round_no":0,"step":0,"rank":1}

# replace the group with 4 processes (round_no is optional but pinned by the UI)
POST /api/runs/{id}/switch  {"process_count":4,"generation":1,"round_no":0}

# the old group waking up late is rejected, progress stays at 1
POST /api/runs/{id}/confirm {"generation":1,"process_count":2,"round_no":0,"step":1,"rank":0}
# -> 409 {"reason":"stale_generation"}

# the new group continues from step 1
GET  /api/runs/{id}/plan?start_step=1&num_steps=1&generation=2&process_count=4&round_no=0
```

A confirmation or switch planned against an older round is rejected with
`409 stale_round`; a `/plan` request pinned to an older generation or process
count is rejected with `409 stale_generation` / `stale_process_count`.

## API summary

| Method | Path | Purpose |
|---|---|---|
| GET | `/api/health` | liveness |
| GET | `/api/process-counts?global_batch=` | divisors of the batch size |
| POST | `/api/runs` | create a round (persists the order) |
| GET | `/api/runs` | list runs |
| GET | `/api/runs/{id}` | run summary, progress, digest, next-step preview |
| GET | `/api/runs/{id}/plan?start_step=&num_steps=` | per-rank assignment (optional `generation`, `process_count`, `round_no` pins) |
| GET | `/api/runs/{id}/order?offset=&limit=` | paginated whole-round order |
| POST | `/api/runs/{id}/switch` | change process count (new generation); optional `round_no` pin |
| POST | `/api/runs/{id}/confirm` | one rank acknowledges one step; `round_no` pins the round |
| POST | `/api/runs/{id}/next-round` | start the next round when complete (optional `generation`, `round_no` pins) |
| POST | `/api/runs/{id}/reset` | demo helper: rewind progress |
