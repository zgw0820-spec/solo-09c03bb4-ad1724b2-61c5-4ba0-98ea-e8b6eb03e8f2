"""Pure sampling-plan logic.

A *round* fixes three numbers: total samples, seed and global batch size.  The
seed produces one permutation of ``0 .. total-1``.  That permutation is cut
into consecutive batches of ``global_batch`` slots (the last batch is padded).
A batch is then cut into ``process_count`` consecutive, equally sized shards --
one per rank.  Changing the process count only re-cuts the *same* slot
sequence, it never regenerates the permutation.
"""

from __future__ import annotations

import hashlib
import sys
from array import array
from collections.abc import Callable

Sample = int | None


def round_seed(run_seed: int, round_no: int) -> int | str:
    """Seed used for round ``round_no``.

    Round 0 uses the user supplied seed verbatim; later rounds derive a stable
    seed from it so the whole multi-round schedule is reproducible.
    """
    if round_no == 0:
        return run_seed
    return f"{run_seed}#round-{round_no}"


def generate_order(total_samples: int, seed: int | str) -> list[int]:
    """Return a permutation of ``range(total_samples)`` driven by ``seed``."""
    order = list(range(total_samples))
    # ``random.Random(int|str)`` is deterministic for a given Python version.
    # The resulting order is persisted, so a restart never re-generates it.
    import random

    random.Random(seed).shuffle(order)
    return order


def steps_for(total_samples: int, global_batch: int) -> int:
    """Number of whole steps needed for one round (ceil division)."""
    return max(1, -(-total_samples // global_batch))


def padding_for_step(total_samples: int, global_batch: int, step: int) -> int:
    """How many slots of ``step`` are padding (non-training) entries."""
    return max(0, (step + 1) * global_batch - total_samples)


def total_padding(total_samples: int, global_batch: int) -> int:
    return steps_for(total_samples, global_batch) * global_batch - total_samples


def encode_order(order: list[int]) -> bytes:
    """Compact, endian-normalised encoding used for persistence."""
    arr = array("q", order)
    if sys.byteorder == "big":
        arr.byteswap()
    return arr.tobytes()


def decode_order(blob: bytes) -> list[int]:
    arr = array("q")
    arr.frombytes(blob)
    if sys.byteorder == "big":
        arr.byteswap()
    return arr.tolist()


def decode_range(blob: bytes, start: int, count: int) -> list[int]:
    """Decode only ``count`` ids starting at ``start``.

    A round can hold tens of millions of ids; a plan or preview only needs a
    few batches, so materialising the whole permutation just to slice it is
    both slow and memory hungry.  The blob is sliced before decoding, so only
    the requested window is ever built into Python ints.
    """
    if count <= 0:
        return []
    total = len(blob) // 8  # encoded as int64
    lo = max(0, min(start, total))
    hi = max(lo, min(start + count, total))
    if hi <= lo:
        return []
    arr = array("q")
    arr.frombytes(blob[lo * 8 : hi * 8])
    if sys.byteorder == "big":
        arr.byteswap()
    return arr.tolist()


def order_digest(blob: bytes) -> str:
    return hashlib.sha256(blob).hexdigest()


def batch_slots(order: list[int], global_batch: int, step: int) -> list[Sample]:
    """The ``global_batch`` slots of ``step``; ``None`` marks tail padding."""
    start = step * global_batch
    chunk: list[Sample] = list(order[start : start + global_batch])
    chunk.extend([None] * (global_batch - len(chunk)))
    return chunk


def shard_slots(slots: list[Sample], process_count: int) -> list[list[Sample]]:
    """Cut a full batch into ``process_count`` consecutive equal shards.

    The caller must guarantee ``process_count`` divides ``len(slots)``.
    """
    if process_count <= 0 or len(slots) % process_count:
        raise ValueError("process_count must divide the batch size")
    width = len(slots) // process_count
    return [slots[i * width : (i + 1) * width] for i in range(process_count)]


def rank_samples(
    order: list[int],
    global_batch: int,
    process_count: int,
    step: int,
    rank: int,
) -> list[Sample]:
    """Expected sample ids (``None`` for padding) for one rank in one step."""
    return shard_slots(batch_slots(order, global_batch, step), process_count)[rank]


def windowed_slot_reader(blob: bytes, lo: int, hi: int) -> Callable[[int], Sample]:
    """``slot_at`` reader for global slots ``[lo, hi)``, ``None`` elsewhere."""
    window = decode_range(blob, lo, max(0, hi - lo))

    def slot_at(offset: int) -> Sample:
        index = offset - lo
        if index < 0 or index >= len(window):
            return None
        return window[index]

    return slot_at


def slot_window(total_samples: int, global_batch: int, step: int, rank: int, process_count: int) -> tuple[int, int]:
    """Global slot range ``[lo, hi)`` that rank ``rank`` trains on in ``step``."""
    width = global_batch // process_count
    lo = step * global_batch + rank * width
    return lo, min(lo + width, total_samples)


def rank_samples_from(
    total_samples: int,
    slot_at: Callable[[int], Sample],
    global_batch: int,
    process_count: int,
    step: int,
    rank: int,
) -> list[Sample]:
    """Same as :func:`rank_samples`, reading slots through ``slot_at``."""
    lo, hi = slot_window(total_samples, global_batch, step, rank, process_count)
    width = global_batch // process_count
    samples = [slot_at(offset) for offset in range(lo, hi)]
    samples.extend([None] * (width - len(samples)))
    return samples


def build_plan(
    order: list[int],
    global_batch: int,
    process_count: int,
    start_step: int,
    num_steps: int,
    confirmed_steps: int,
) -> list[dict]:
    """Per-rank assignment for ``num_steps`` consecutive steps."""
    total = len(order)

    def slot_at(offset: int) -> Sample:
        return order[offset] if 0 <= offset < total else None

    return build_plan_from(
        total,
        slot_at,
        global_batch,
        process_count,
        start_step,
        num_steps,
        confirmed_steps,
    )


def build_plan_from(
    total_samples: int,
    slot_at: Callable[[int], Sample],
    global_batch: int,
    process_count: int,
    start_step: int,
    num_steps: int,
    confirmed_steps: int,
) -> list[dict]:
    """Same as :func:`build_plan`, but reads slots through ``slot_at``.

    ``slot_at(i)`` returns the sample at global slot ``i`` (``None`` for
    padding).  Callers such as the API pass a ranged decoder, so a plan for a
    few batches does not decode the whole round.
    """
    steps = steps_for(total_samples, global_batch)
    last = min(start_step + num_steps, steps)
    plan: list[dict] = []
    for step in range(start_step, last):
        slots = [
            slot_at(offset)
            for offset in range(step * global_batch, (step + 1) * global_batch)
        ]
        shards = shard_slots(slots, process_count)
        width = len(shards[0]) if shards else 0
        plan.append(
            {
                "step": step,
                "global_slot_start": step * global_batch,
                "confirmed": step < confirmed_steps,
                "padding_slots": sum(1 for value in slots if value is None),
                "ranks": [
                    {
                        "rank": rank,
                        "slot_start": step * global_batch + rank * width,
                        "samples": shard,
                        "padding_slots": sum(1 for value in shard if value is None),
                    }
                    for rank, shard in enumerate(shards)
                ],
            }
        )
    return plan


def valid_process_counts(global_batch: int) -> list[int]:
    """All process counts that evenly divide the global batch size."""
    if global_batch < 1:
        return []
    counts: list[int] = []
    i = 1
    while i * i <= global_batch:
        if global_batch % i == 0:
            counts.append(i)
            if i != global_batch // i:
                counts.append(global_batch // i)
        i += 1
    return sorted(counts)
