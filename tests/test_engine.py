"""Unit tests for the pure sampling engine."""

import pytest

from app import engine


def test_order_is_permutation_and_deterministic():
    a = engine.generate_order(1000, 42)
    b = engine.generate_order(1000, 42)
    c = engine.generate_order(1000, 43)
    assert sorted(a) == list(range(1000))
    assert a == b
    assert a != c


def test_each_id_appears_exactly_once_across_round():
    order = engine.generate_order(53, 7)
    slots = []
    for step in range(engine.steps_for(53, 8)):
        slots.extend(engine.batch_slots(order, 8, step))
    real = [s for s in slots if s is not None]
    assert sorted(real) == list(range(53))
    assert len(slots) == 56  # 7 steps * 8
    assert slots.count(None) == engine.total_padding(53, 8) == 3


def test_padding_only_in_last_batch():
    order = engine.generate_order(53, 7)
    assert engine.padding_for_step(53, 8, 5) == 0
    assert engine.padding_for_step(53, 8, 6) == 3


def test_shards_are_consecutive_and_cover_batch():
    order = engine.generate_order(64, 1)
    slots = engine.batch_slots(order, 16, 2)
    shards = engine.shard_slots(slots, 4)
    assert [len(s) for s in shards] == [4, 4, 4, 4]
    assert [v for s in shards for v in s] == slots


def test_process_count_must_divide_batch():
    slots = list(range(8))
    with pytest.raises(ValueError):
        engine.shard_slots(slots, 3)


def test_switching_process_count_preserves_slot_sequence():
    order = engine.generate_order(37, 5)
    a = []
    for step in range(engine.steps_for(37, 12)):
        for rank in range(3):
            a.extend(engine.rank_samples(order, 12, 3, step, rank))
    b = []
    for step in range(engine.steps_for(37, 12)):
        for rank in range(6):
            b.extend(engine.rank_samples(order, 12, 6, step, rank))
    assert a == b  # same slots, only regrouped


def test_valid_process_counts():
    assert engine.valid_process_counts(12) == [1, 2, 3, 4, 6, 12]
    assert engine.valid_process_counts(7) == [1, 7]


def test_order_roundtrip_encoding():
    order = engine.generate_order(500, "seed-text")
    blob = engine.encode_order(order)
    assert engine.decode_order(blob) == order
    assert len(engine.order_digest(blob)) == 64


def test_windowed_decode_matches_full_decode():
    order = engine.generate_order(1234, 99)
    blob = engine.encode_order(order)
    for start, count in [(0, 16), (7, 64), (1200, 100), (5000, 10)]:
        assert engine.decode_range(blob, start, count) == order[
            start : start + count
        ]


def test_rank_samples_from_matches_full_decode():
    order = engine.generate_order(53, 7)
    blob = engine.encode_order(order)
    for pc in (1, 2, 4, 8):
        for step in range(engine.steps_for(53, 8)):
            for rank in range(pc):
                lo, hi = engine.slot_window(53, 8, step, rank, pc)
                got = engine.rank_samples_from(
                    53,
                    engine.windowed_slot_reader(blob, lo, hi),
                    8,
                    pc,
                    step,
                    rank,
                )
                want = engine.rank_samples(order, 8, pc, step, rank)
                assert got == want, (pc, step, rank, got, want)


def test_build_plan_from_matches_build_plan():
    order = engine.generate_order(53, 7)
    blob = engine.encode_order(order)
    for start, count in [(0, 1), (0, 7), (3, 2), (6, 3)]:
        lo = start * 8
        hi = min(53, (start + count) * 8)
        reader = engine.windowed_slot_reader(blob, lo, hi)
        got = engine.build_plan_from(53, reader, 8, 4, start, count, 0)
        want = engine.build_plan(order, 8, 4, start, count, 0)
        assert got == want


def test_build_plan_from_last_step_pads_outside_window():
    order = engine.generate_order(53, 7)
    blob = engine.encode_order(order)
    step = engine.steps_for(53, 8) - 1
    lo = step * 8
    hi = min(53, (step + 1) * 8)
    reader = engine.windowed_slot_reader(blob, lo, hi)
    got = engine.build_plan_from(53, reader, 8, 2, step, 1, 0)
    want = engine.build_plan(order, 8, 2, step, 1, 0)
    assert got == want
    flat = [v for rk in got[0]["ranks"] for v in rk["samples"]]
    assert flat.count(None) == engine.padding_for_step(53, 8, step)
