"""
pipeline/sfm.py

Fourth stage of the SfM pipeline: extracted frames → COLMAP sparse model.

Runs pycolmap's incremental SfM pipeline in three sequential steps:
  1. Feature extraction — SIFT keypoints + descriptors written to a SQLite
     database.
  2. Feature matching — for each selected image pair, match descriptors and
     run geometric verification (RANSAC fundamental/essential matrix).
  3. Incremental mapping — register cameras one by one, triangulate 3D points,
     and run bundle adjustment periodically to refine poses and point
     positions.

The result is a COLMAP-format sparse model (cameras.bin, images.bin,
points3D.bin) written under workspace_dir/sparse/<n>/ where n is an
integer index assigned by COLMAP (usually 0 for the largest component).

Runtime note: on a CPU-only laptop, expect 5–20 minutes for ~100 frames
with exhaustive matching, or 2–8 minutes with sequential matching.
"""

from pathlib import Path

import pycolmap


# ── Matcher config names → pycolmap call ──────────────────────────────────────

# These string keys mirror hloc's naming convention so the parameter can be
# swapped in Milestone 5 without changing the call site.
_SEQUENTIAL_MATCHER = "sequential"
_EXHAUSTIVE_MATCHERS = {"exhaustive", "NN-ratio"}

# ── Feature config names ──────────────────────────────────────────────────────

_SUPPORTED_FEATURE_CONFIGS = {"sift"}


def run_sfm(
    image_dir: Path,
    workspace_dir: Path,
    feature_config: str = "sift",
    matcher_config: str = "sequential",
) -> Path:
    """Run the full SfM pipeline on a directory of images.

    Extracts SIFT features, matches them across image pairs, and runs
    incremental mapping to recover camera poses and 3D point positions.
    Returns the path to the sparse model directory with the most registered
    cameras (usually ``workspace_dir/sparse/0/``).

    Parameters
    ----------
    image_dir:
        Directory containing the input JPEG frames (output of extract_frames).
        Must exist and contain at least a few images.
    workspace_dir:
        Root directory for all COLMAP outputs. The database and sparse model
        subdirectories are created here. Safe to re-run: existing outputs are
        overwritten.
    feature_config:
        Feature extractor to use. Only ``"sift"`` is supported in Milestone 3.
        The parameter exists so the call site stays stable when SuperPoint is
        added in Milestone 5.
    matcher_config:
        Matching strategy:
          - ``"sequential"`` (default): match each frame against the next
            ``overlap`` frames in filename order. Fast; works well when
            frames are temporally/spatially close. Recommended for a
            video walkabout.
          - ``"exhaustive"`` or ``"NN-ratio"``: match every pair of frames.
            Catches cross-video matches that sequential misses, but is
            O(N²) in runtime — slow for >150 frames.

    Returns
    -------
    Path
        Path to the sparse model directory (contains cameras.bin, images.bin,
        points3D.bin). Raises if mapping produced no reconstruction.

    Raises
    ------
    FileNotFoundError
        If ``image_dir`` does not exist.
    ValueError
        If ``feature_config`` or ``matcher_config`` is not recognised.
    RuntimeError
        If incremental mapping produced zero reconstructions (all images
        failed to register).
    """
    image_dir = Path(image_dir)
    workspace_dir = Path(workspace_dir)

    if not image_dir.exists():
        raise FileNotFoundError(f"image_dir does not exist: {image_dir}")

    if feature_config not in _SUPPORTED_FEATURE_CONFIGS:
        raise ValueError(
            f"Unsupported feature_config {feature_config!r}. "
            f"Supported: {sorted(_SUPPORTED_FEATURE_CONFIGS)}"
        )

    if matcher_config not in (_EXHAUSTIVE_MATCHERS | {_SEQUENTIAL_MATCHER}):
        supported = sorted(_EXHAUSTIVE_MATCHERS | {_SEQUENTIAL_MATCHER})
        raise ValueError(
            f"Unsupported matcher_config {matcher_config!r}. "
            f"Supported: {supported}"
        )

    # ── Workspace layout ──────────────────────────────────────────────────────

    workspace_dir.mkdir(parents=True, exist_ok=True)
    database_path = workspace_dir / "database.db"
    sparse_dir = workspace_dir / "sparse"
    sparse_dir.mkdir(exist_ok=True)

    # ── Step 1: Feature extraction ────────────────────────────────────────────

    print(f"[sfm] Extracting {feature_config.upper()} features from {image_dir} …")

    # Force CPU: has_cuda is False on this machine, but we set use_gpu=False
    # explicitly so the code is portable and the intent is clear.
    extraction_options = pycolmap.FeatureExtractionOptions()
    extraction_options.use_gpu = False
    extraction_options.sift.max_num_features = 8000   # matches feature_extraction.py default.

    pycolmap.extract_features(
        database_path=str(database_path),
        image_path=str(image_dir),
        extraction_options=extraction_options,
    )
    print("[sfm] Feature extraction complete.")

    # ── Step 2: Feature matching ──────────────────────────────────────────────

    # Disable GPU matching: same reasoning as extraction.
    matching_options = pycolmap.FeatureMatchingOptions()
    matching_options.use_gpu = False

    if matcher_config in _EXHAUSTIVE_MATCHERS:
        print("[sfm] Running exhaustive matching (all pairs) …")
        pycolmap.match_exhaustive(
            database_path=str(database_path),
            matching_options=matching_options,
        )
    else:
        # Sequential matching: each frame is matched against the next `overlap`
        # frames by filename sort order. overlap=20 is higher than the default
        # of 10 to tolerate per-video gaps when multiple videos share the same
        # output directory.
        print("[sfm] Running sequential matching (overlap=20) …")
        pairing_options = pycolmap.SequentialPairingOptions()
        pairing_options.overlap = 20

        pycolmap.match_sequential(
            database_path=str(database_path),
            matching_options=matching_options,
            pairing_options=pairing_options,
        )

    print("[sfm] Feature matching done.")

    # ── Step 3: Incremental mapping ───────────────────────────────────────────

    print("[sfm] Running incremental mapping … (this takes a while)")

    pipeline_options = pycolmap.IncrementalPipelineOptions()
    # num_threads=-1 uses all available CPU cores for bundle adjustment.
    pipeline_options.num_threads = -1

    # Returns dict[int, Reconstruction] where each key is a reconstruction
    # component index. Disconnected image sets produce separate components.
    reconstructions = pycolmap.incremental_mapping(
        database_path=str(database_path),
        image_path=str(image_dir),
        output_path=str(sparse_dir),
        options=pipeline_options,
    )

    if not reconstructions:
        raise RuntimeError(
            "Incremental mapping produced no reconstructions. "
            "Check that image_dir contains enough images with overlap."
        )

    # ── Select the best reconstruction by scanning the output directories ────

    # incremental_mapping writes each component to sparse_dir/<n>/ as it runs.
    # The in-memory dict key and the on-disk directory index are NOT guaranteed
    # to match (COLMAP assigns them independently), so we select the best model
    # by loading each written directory and comparing registered image counts.
    # This is the only reliable approach — the in-memory dict snapshots the
    # seed state, not the final grown state, for some components.
    best_model_path: Path | None = None
    best_reg_count = 0

    for model_dir in sorted(sparse_dir.iterdir()):
        if not model_dir.is_dir():
            continue
        try:
            candidate = pycolmap.Reconstruction(str(model_dir))
            count = candidate.num_reg_images()
            print(
                f"[sfm] sparse/{model_dir.name}: "
                f"{count} images, {candidate.num_points3D()} points"
            )
            if count > best_reg_count:
                best_reg_count = count
                best_model_path = model_dir
        except Exception as exc:
            print(f"[sfm] sparse/{model_dir.name}: could not load ({exc})")

    if best_model_path is None:
        raise RuntimeError(
            "Could not load any reconstruction from disk. "
            f"Check {sparse_dir} for written model directories."
        )

    print(
        f"[sfm] Done. Best model: sparse/{best_model_path.name} — "
        f"{best_reg_count} images registered."
    )
    return best_model_path
