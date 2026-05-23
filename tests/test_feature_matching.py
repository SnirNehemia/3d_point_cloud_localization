"""
tests/test_feature_matching.py

Tests for pipeline/feature_matching.py.

We test with synthetic descriptor arrays rather than real SIFT descriptors so
the tests run without any image files and are deterministic. The key
invariants verified are:

  1. Output shape is always (M, 2) with dtype int32.
  2. Identical descriptor sets produce the maximum possible matches.
  3. A stricter ratio threshold produces fewer (or equal) matches.
  4. Edge cases (empty arrays, single-row arrays) return empty results
     rather than crashing.
"""

import numpy as np
import pytest

from pipeline.feature_matching import match_descriptors_flann


# ── Helpers ───────────────────────────────────────────────────────────────────

def _make_random_descriptors(n: int, seed: int = 0) -> np.ndarray:
    """Return (n, 128) float32 array of unit-normalised random descriptors.

    Unit-normalising mimics what SIFT does internally and keeps distances in
    a predictable range (0–2) regardless of n, which makes ratio-test
    thresholds behave consistently across test cases.
    """
    rng = np.random.default_rng(seed)
    raw = rng.standard_normal((n, 128)).astype(np.float32)
    # Avoid division by zero for the (astronomically unlikely) all-zero row.
    norms = np.linalg.norm(raw, axis=1, keepdims=True)
    norms = np.where(norms == 0, 1.0, norms)
    return raw / norms


# ── Tests ─────────────────────────────────────────────────────────────────────

def test_output_shape_and_dtype() -> None:
    """Output is always a 2-column int32 array."""
    descriptors_a = _make_random_descriptors(50, seed=1)
    descriptors_b = _make_random_descriptors(50, seed=2)

    match_pairs = match_descriptors_flann(descriptors_a, descriptors_b)

    assert match_pairs.ndim == 2, f"Expected 2-D array, got ndim={match_pairs.ndim}"
    assert match_pairs.shape[1] == 2, (
        f"Expected 2 columns, got shape {match_pairs.shape}"
    )
    assert match_pairs.dtype == np.int32, (
        f"Expected int32, got dtype {match_pairs.dtype}"
    )


def test_identical_descriptors_produce_matches() -> None:
    """Matching a descriptor set against itself should return N matches
    (every descriptor's nearest neighbour is itself, which trivially passes
    any ratio threshold because distance_1 = 0 < ratio * distance_2)."""
    n = 30
    descriptors = _make_random_descriptors(n, seed=3)

    match_pairs = match_descriptors_flann(descriptors, descriptors)

    # With identical inputs the ratio test always passes (distance to self = 0).
    assert len(match_pairs) == n, (
        f"Expected {n} self-matches, got {len(match_pairs)}"
    )


def test_stricter_ratio_gives_fewer_matches() -> None:
    """A lower lowe_ratio is more selective and should produce ≤ matches."""
    descriptors_a = _make_random_descriptors(100, seed=4)
    descriptors_b = _make_random_descriptors(100, seed=5)

    matches_loose = match_descriptors_flann(descriptors_a, descriptors_b, lowe_ratio=0.9)
    matches_strict = match_descriptors_flann(descriptors_a, descriptors_b, lowe_ratio=0.5)

    assert len(matches_strict) <= len(matches_loose), (
        f"Strict ratio ({len(matches_strict)}) should give ≤ matches than "
        f"loose ratio ({len(matches_loose)})"
    )


def test_empty_descriptors_a_returns_empty() -> None:
    """Empty first array returns (0, 2) int32 without crashing."""
    empty = np.empty((0, 128), dtype=np.float32)
    descriptors_b = _make_random_descriptors(10, seed=6)

    result = match_descriptors_flann(empty, descriptors_b)

    assert result.shape == (0, 2), f"Expected (0, 2), got {result.shape}"


def test_empty_descriptors_b_returns_empty() -> None:
    """Empty second array returns (0, 2) int32 without crashing."""
    descriptors_a = _make_random_descriptors(10, seed=7)
    empty = np.empty((0, 128), dtype=np.float32)

    result = match_descriptors_flann(descriptors_a, empty)

    assert result.shape == (0, 2), f"Expected (0, 2), got {result.shape}"


def test_single_row_descriptors_b_returns_empty() -> None:
    """When descriptors_b has only one row, the ratio test cannot be applied
    (no second neighbour exists) so the result must be empty, not a crash."""
    descriptors_a = _make_random_descriptors(10, seed=8)
    single_row = _make_random_descriptors(1, seed=9)

    result = match_descriptors_flann(descriptors_a, single_row)

    assert result.shape == (0, 2), f"Expected (0, 2), got {result.shape}"


def test_indices_are_in_valid_range() -> None:
    """Returned indices must be valid row indices into descriptors_a and _b."""
    n_a, n_b = 40, 60
    descriptors_a = _make_random_descriptors(n_a, seed=10)
    descriptors_b = _make_random_descriptors(n_b, seed=11)

    match_pairs = match_descriptors_flann(descriptors_a, descriptors_b)

    if len(match_pairs) > 0:
        assert match_pairs[:, 0].min() >= 0 and match_pairs[:, 0].max() < n_a, (
            "Column 0 (index into descriptors_a) is out of range"
        )
        assert match_pairs[:, 1].min() >= 0 and match_pairs[:, 1].max() < n_b, (
            "Column 1 (index into descriptors_b) is out of range"
        )
