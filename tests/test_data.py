"""Tests for dataset generation."""

from verity_ml.data import LABELS, generate_dataset, load_dataset, write_dataset


def test_generate_dataset_has_all_labels():
    rows = generate_dataset(n_per_class=10, seed=1)
    assert len(rows) == 30
    assert {r["label"] for r in rows} == set(LABELS)
    assert all(r["text"] for r in rows)


def test_generate_dataset_is_deterministic():
    assert generate_dataset(seed=42) == generate_dataset(seed=42)
    assert generate_dataset(seed=42) != generate_dataset(seed=7)


def test_write_and_load_dataset_roundtrip(tmp_path):
    path = tmp_path / "dataset.csv"
    assert write_dataset(path, n_per_class=5, seed=3) == 15
    rows = load_dataset(path)
    assert len(rows) == 15
    assert all(set(r) == {"text", "label"} for r in rows)
