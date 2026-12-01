"""SQLite-backed run/round state with the confirmation state machine.

Invariants enforced here (and covered by tests):

* A round stores exactly one shuffled order; switching the process count never
  rewrites it.
* ``confirmed_steps`` only ever advances by one, when *every* rank of the
  current process group has acknowledged that step against the expected
  per-rank sample list.
* Any acknowledgement carrying a stale ``generation`` (i.e. from a process
  group that was replaced by a switch) is rejected and leaves progress
  untouched.  A stale ``round_no`` or ``process_count`` is rejected the same
  way, so a plan built for an older group/round can never advance a newer one.
* Run metadata and round data that form one API payload are read from a single
  SQLite snapshot (:meth:`Store.get_state`), so a concurrent switch or round
  change cannot be half-mixed into a response.
* Unconfirmed progress is preserved by a switch; a round only advances when
  every step is confirmed, and the next permutation is generated outside the
  write transaction so slow generation never blocks switching.
"""

from __future__ import annotations

import json
import os
import sqlite3
import threading
import time
import uuid
from contextlib import contextmanager
from dataclasses import dataclass

from . import engine

SCHEMA = """
CREATE TABLE IF NOT EXISTS runs (
    id             TEXT PRIMARY KEY,
    total_samples  INTEGER NOT NULL,
    seed           TEXT    NOT NULL,
    global_batch   INTEGER NOT NULL,
    process_count  INTEGER NOT NULL,
    generation     INTEGER NOT NULL,
    current_round  INTEGER NOT NULL,
    created_at     REAL    NOT NULL
);

CREATE TABLE IF NOT EXISTS rounds (
    run_id          TEXT    NOT NULL,
    round_no        INTEGER NOT NULL,
    seed            TEXT    NOT NULL,
    total_samples   INTEGER NOT NULL,
    global_batch    INTEGER NOT NULL,
    order_blob      BLOB    NOT NULL,
    order_digest    TEXT    NOT NULL,
    confirmed_steps INTEGER NOT NULL DEFAULT 0,
    PRIMARY KEY (run_id, round_no)
);

CREATE TABLE IF NOT EXISTS step_acks (
    run_id     TEXT    NOT NULL,
    round_no   INTEGER NOT NULL,
    generation INTEGER NOT NULL,
    step       INTEGER NOT NULL,
    rank       INTEGER NOT NULL,
    samples    TEXT    NOT NULL,
    created_at REAL    NOT NULL,
    PRIMARY KEY (run_id, round_no, generation, step, rank)
);
"""


class StoreError(Exception):
    """Domain error carrying an HTTP-ish code."""

    def __init__(self, message: str, status: int = 409, reason: str = "conflict"):
        super().__init__(message)
        self.status = status
        self.reason = reason


@dataclass
class RunRow:
    id: str
    total_samples: int
    seed: str
    global_batch: int
    process_count: int
    generation: int
    current_round: int
    created_at: float


@dataclass
class RoundRow:
    run_id: str
    round_no: int
    seed: str
    total_samples: int
    global_batch: int
    order_blob: bytes
    order_digest: str
    confirmed_steps: int


@dataclass
class RunState:
    """A run row and one round row read from the same committed snapshot."""

    run: RunRow
    round: RoundRow

    @property
    def round_no(self) -> int:
        return self.round.round_no


def _seed_text(seed: int | str) -> str:
    return str(seed)


def _seed_value(text: str) -> int | str:
    try:
        return int(text)
    except ValueError:
        return text


class Store:
    def __init__(self, path: str):
        self.path = path
        self._lock = threading.RLock()
        self._conn: sqlite3.Connection | None = None

    def _connection(self) -> sqlite3.Connection:
        """Open the database on first use so importing never touches disk."""
        if self._conn is None:
            directory = os.path.dirname(os.path.abspath(self.path))
            os.makedirs(directory, exist_ok=True)
            conn = sqlite3.connect(
                self.path, check_same_thread=False, isolation_level=None, timeout=30
            )
            conn.row_factory = sqlite3.Row
            conn.execute("PRAGMA journal_mode=WAL")
            conn.execute("PRAGMA synchronous=NORMAL")
            conn.execute("PRAGMA foreign_keys=ON")
            conn.executescript(SCHEMA)
            self._conn = conn
        return self._conn

    # ------------------------------------------------------------------ utils
    @contextmanager
    def txn(self):
        with self._lock:
            conn = self._connection()
            conn.execute("BEGIN IMMEDIATE")
            try:
                yield conn
            except BaseException:
                conn.execute("ROLLBACK")
                raise
            else:
                conn.execute("COMMIT")

    @contextmanager
    def read(self):
        """One committed snapshot for every query in the block.

        ``BEGIN``/``COMMIT`` keeps the run row and the round row of the same
        payload from straddling a concurrent switch or round change (WAL gives
        snapshot isolation), and the block never holds a write lock, so slow
        plan materialisation cannot block writers.
        """
        with self._lock:
            conn = self._connection()
            conn.execute("BEGIN")
            try:
                yield conn
            except BaseException:
                conn.execute("ROLLBACK")
                raise
            else:
                conn.execute("COMMIT")

    # ------------------------------------------------------------------ reads
    def _run(self, conn, run_id: str) -> RunRow:
        row = conn.execute("SELECT * FROM runs WHERE id = ?", (run_id,)).fetchone()
        if row is None:
            raise StoreError(f"unknown run {run_id}", 404, "not_found")
        return RunRow(**dict(row))

    def _round(self, conn, run_id: str, round_no: int) -> RoundRow:
        row = conn.execute(
            "SELECT * FROM rounds WHERE run_id = ? AND round_no = ?",
            (run_id, round_no),
        ).fetchone()
        if row is None:
            raise StoreError(
                f"unknown round {round_no} for run {run_id}", 404, "not_found"
            )
        return RoundRow(**dict(row))

    def _state(self, conn, run_id: str) -> RunState:
        """Run row + current round row from one connection (caller owns it)."""
        run = self._run(conn, run_id)
        return RunState(run=run, round=self._round(conn, run_id, run.current_round))

    def get_run(self, run_id: str) -> RunRow:
        with self.read() as conn:
            return self._run(conn, run_id)

    def get_round(self, run_id: str, round_no: int | None = None) -> RoundRow:
        with self.read() as conn:
            run = self._run(conn, run_id)
            return self._round(conn, run_id, run.current_round if round_no is None else round_no)

    def get_state(self, run_id: str, round_no: int | None = None) -> RunState:
        """Read the run row and its round in one connection / snapshot.

        Every field of a caller-visible plan (round, generation, process count,
        confirmed steps, order) must come from this single read, otherwise a
        concurrent switch or round change can be mixed into one payload.
        """
        with self.read() as conn:
            run = self._run(conn, run_id)
            if round_no is not None and round_no != run.current_round:
                raise StoreError(
                    f"round {round_no} is not current (current is {run.current_round})",
                    409,
                    "stale_round",
                )
            return RunState(run=run, round=self._round(conn, run_id, run.current_round))

    def list_runs(self) -> list[RunRow]:
        with self.read() as conn:
            rows = conn.execute(
                "SELECT * FROM runs ORDER BY created_at DESC"
            ).fetchall()
            return [RunRow(**dict(r)) for r in rows]

    def list_states(self) -> list[RunState]:
        """Every run together with its current round, from one snapshot."""
        with self.read() as conn:
            rows = conn.execute(
                "SELECT * FROM runs ORDER BY created_at DESC"
            ).fetchall()
            return [self._state(conn, r["id"]) for r in rows]

    def order(self, run_id: str, round_no: int | None = None) -> list[int]:
        return engine.decode_order(self.get_round(run_id, round_no).order_blob)

    def acks_for(self, run_id: str, round_no: int, generation: int, step: int) -> dict[int, list]:
        with self.read() as conn:
            rows = conn.execute(
                "SELECT rank, samples FROM step_acks "
                "WHERE run_id=? AND round_no=? AND generation=? AND step=? "
                "ORDER BY rank",
                (run_id, round_no, generation, step),
            ).fetchall()
        return {r["rank"]: json.loads(r["samples"]) for r in rows}

    # ----------------------------------------------------------------- writes
    def create_run(
        self,
        *,
        total_samples: int,
        seed: int | str,
        global_batch: int,
        process_count: int,
        run_id: str | None = None,
    ) -> RunRow:
        """Create a round and persist its order.

        Validation and the (potentially slow) permutation generation happen
        before ``BEGIN IMMEDIATE``, so creating a large run never holds the
        write lock needed by a concurrent switch or round change.
        """
        if total_samples < 1:
            raise StoreError("total_samples must be >= 1", 422, "invalid_request")
        if global_batch < 1:
            raise StoreError("global_batch must be >= 1", 422, "invalid_request")
        if global_batch % process_count != 0:
            raise StoreError(
                f"process_count {process_count} must divide global_batch {global_batch}",
                422,
                "invalid_request",
            )
        run_id = run_id or uuid.uuid4().hex[:12]
        seed_text = _seed_text(seed)
        order = engine.generate_order(total_samples, seed_text)
        blob = engine.encode_order(order)
        digest = engine.order_digest(blob)
        now = time.time()
        with self.txn() as conn:
            if conn.execute("SELECT 1 FROM runs WHERE id = ?", (run_id,)).fetchone():
                raise StoreError(f"run {run_id} already exists", 409, "conflict")
            conn.execute(
                "INSERT INTO runs (id,total_samples,seed,global_batch,process_count,"
                "generation,current_round,created_at) VALUES (?,?,?,?,?,?,?,?)",
                (run_id, total_samples, seed_text, global_batch, process_count, 1, 0, now),
            )
            conn.execute(
                "INSERT INTO rounds (run_id,round_no,seed,total_samples,global_batch,"
                "order_blob,order_digest,confirmed_steps) VALUES (?,?,?,?,?,?,?,0)",
                (run_id, 0, seed_text, total_samples, global_batch, blob, digest),
            )
        return self.get_run(run_id)

    def switch_process_count(
        self,
        run_id: str,
        process_count: int,
        expected_generation: int,
        expected_round: int | None = None,
    ) -> RunRow:
        """Rotate to a new process group.

        The round order is untouched: the same slots are re-cut into a new
        number of equal shards.  Unconfirmed progress is preserved.

        ``expected_round`` (when supplied) rejects a switch planned against a
        round that has since been replaced, so a late switch cannot rotate the
        generation of a newer round.
        """
        with self.txn() as conn:
            run = self._run(conn, run_id)
            if expected_round is not None and expected_round != run.current_round:
                raise StoreError(
                    f"stale round {expected_round}; current is {run.current_round}",
                    409,
                    "stale_round",
                )
            if run.generation != expected_generation:
                raise StoreError(
                    f"stale generation {expected_generation}; current is {run.generation}",
                    409,
                    "stale_generation",
                )
            if run.global_batch % process_count != 0:
                raise StoreError(
                    f"process_count {process_count} must divide global_batch "
                    f"{run.global_batch}",
                    422,
                    "invalid_request",
                )
            conn.execute(
                "UPDATE runs SET process_count = ?, generation = generation + 1 WHERE id = ?",
                (process_count, run_id),
            )
        return self.get_run(run_id)

    def start_next_round(
        self,
        run_id: str,
        expected_generation: int | None = None,
        expected_round: int | None = None,
    ) -> RunRow:
        """Begin a fresh round once every step of the current one is confirmed.

        The new permutation is computed *before* the write transaction and the
        completeness check it depends on is repeated inside it, so generating
        a large order never blocks a concurrent switch.
        """
        # Optimistic pre-read: the seed only depends on immutable run fields,
        # so the result is valid whatever commits in the meantime.
        run = self.get_run(run_id)
        if expected_round is not None and expected_round != run.current_round:
            raise StoreError(
                f"stale round {expected_round}; current is {run.current_round}",
                409,
                "stale_round",
            )
        next_no = run.current_round + 1
        derived = engine.round_seed(_seed_value(run.seed), next_no)
        order = engine.generate_order(run.total_samples, derived)
        blob = engine.encode_order(order)
        digest = engine.order_digest(blob)

        with self.txn() as conn:
            run = self._run(conn, run_id)
            if expected_round is not None and expected_round != run.current_round:
                raise StoreError(
                    f"stale round {expected_round}; current is {run.current_round}",
                    409,
                    "stale_round",
                )
            if expected_generation is not None and expected_generation != run.generation:
                raise StoreError(
                    f"stale generation {expected_generation}; current is {run.generation}",
                    409,
                    "stale_generation",
                )
            rnd = self._round(conn, run_id, run.current_round)
            steps = engine.steps_for(rnd.total_samples, rnd.global_batch)
            if rnd.confirmed_steps < steps:
                raise StoreError(
                    f"round {rnd.round_no} has {steps - rnd.confirmed_steps} "
                    "unconfirmed step(s)",
                    409,
                    "round_incomplete",
                )
            if run.current_round + 1 != next_no:
                raise StoreError(
                    f"round already advanced to {run.current_round}", 409, "stale_round"
                )
            conn.execute(
                "INSERT INTO rounds (run_id,round_no,seed,total_samples,global_batch,"
                "order_blob,order_digest,confirmed_steps) VALUES (?,?,?,?,?,?,?,0)",
                (
                    run_id,
                    next_no,
                    _seed_text(derived),
                    run.total_samples,
                    run.global_batch,
                    blob,
                    digest,
                ),
            )
            conn.execute(
                "UPDATE runs SET current_round = ?, generation = generation + 1 WHERE id = ?",
                (next_no, run_id),
            )
        return self.get_run(run_id)

    def confirm_step(
        self,
        *,
        run_id: str,
        generation: int,
        process_count: int,
        round_no: int | None,
        step: int,
        rank: int,
        samples: list | None,
    ) -> dict:
        """Record one rank's acknowledgement for one whole step.

        Everything is validated against the run/round rows read inside the
        same write transaction, so a confirmation planned against an earlier
        generation, process count or round is rejected instead of being
        re-cut against the newer state.  Advancing ``confirmed_steps`` happens
        only in this transaction, after every rank has acked.

        ``round_no`` may be omitted only for clients that predate it; the
        transaction then assumes the current round.  A plan built by the UI
        always pins it.
        """
        with self.txn() as conn:
            run = self._run(conn, run_id)
            if round_no is None:
                round_no = run.current_round
            elif round_no != run.current_round:
                raise StoreError(
                    f"round {round_no} is not current (current is {run.current_round})",
                    409,
                    "stale_round",
                )
            rnd = self._round(conn, run_id, round_no)

            if generation != run.generation:
                raise StoreError(
                    f"stale generation {generation}; current is {run.generation}",
                    409,
                    "stale_generation",
                )
            if process_count != run.process_count:
                raise StoreError(
                    f"process_count {process_count} does not match the active "
                    f"group ({run.process_count})",
                    409,
                    "stale_process_count",
                )
            steps = engine.steps_for(rnd.total_samples, rnd.global_batch)
            if step < 0 or step >= steps:
                raise StoreError(
                    f"step {step} outside round (0..{steps - 1})", 422, "invalid_request"
                )
            if rank < 0 or rank >= run.process_count:
                raise StoreError(
                    f"rank {rank} outside process group (0..{run.process_count - 1})",
                    422,
                    "invalid_request",
                )
            if step < rnd.confirmed_steps:
                return {
                    "status": "duplicate",
                    "confirmed_steps": rnd.confirmed_steps,
                    "message": f"step {step} was already confirmed",
                }
            if step > rnd.confirmed_steps:
                raise StoreError(
                    f"step {step} is out of order; next required step is "
                    f"{rnd.confirmed_steps}",
                    409,
                    "out_of_order",
                )

            # Decode only this rank's window instead of the whole round; a
            # large round would otherwise be re-decoded on every ack.
            lo, hi = engine.slot_window(
                rnd.total_samples, rnd.global_batch, step, rank, run.process_count
            )
            expected = engine.rank_samples_from(
                rnd.total_samples,
                engine.windowed_slot_reader(rnd.order_blob, lo, hi),
                rnd.global_batch,
                run.process_count,
                step,
                rank,
            )
            if samples is not None:
                received = [None if s is None else int(s) for s in samples]
                if received != expected:
                    raise StoreError(
                        "reported samples do not match this rank's assignment",
                        409,
                        "sample_mismatch",
                    )
            conn.execute(
                "INSERT OR REPLACE INTO step_acks "
                "(run_id,round_no,generation,step,rank,samples,created_at) "
                "VALUES (?,?,?,?,?,?,?)",
                (run_id, round_no, generation, step, rank, json.dumps(expected), time.time()),
            )
            acked = {
                r["rank"]
                for r in conn.execute(
                    "SELECT rank FROM step_acks WHERE run_id=? AND round_no=? "
                    "AND generation=? AND step=?",
                    (run_id, round_no, generation, step),
                ).fetchall()
            }
            missing = sorted(set(range(run.process_count)) - acked)
            if missing:
                return {
                    "status": "partial",
                    "confirmed_steps": rnd.confirmed_steps,
                    "missing_ranks": missing,
                    "message": f"waiting for rank(s) {missing}",
                }
            conn.execute(
                "UPDATE rounds SET confirmed_steps = ? WHERE run_id=? AND round_no=?",
                (step + 1, run_id, round_no),
            )
            confirmed = step + 1
            conn.execute(
                "DELETE FROM step_acks WHERE run_id=? AND round_no=? AND step<?",
                (run_id, round_no, confirmed),
            )
            return {
                "status": "advanced",
                "confirmed_steps": confirmed,
                "message": f"step {step} fully confirmed",
            }

    def reset_run(self, run_id: str) -> RunRow:
        """Test/demo helper: keep the configured round but drop progress."""
        with self.txn() as conn:
            run = self._run(conn, run_id)
            conn.execute(
                "UPDATE rounds SET confirmed_steps = 0 WHERE run_id=? AND round_no=?",
                (run_id, run.current_round),
            )
            conn.execute(
                "DELETE FROM step_acks WHERE run_id=? AND round_no=?",
                (run_id, run.current_round),
            )
            conn.execute(
                "UPDATE runs SET generation = generation + 1 WHERE id = ?", (run_id,)
            )
        return self.get_run(run_id)
