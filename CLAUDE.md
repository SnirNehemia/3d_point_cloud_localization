# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project Overview

Structure-from-motion pipeline to reconstruct a 3D point cloud of an outdoor statue from Samsung S21 FE video, then localize query images within that scene. CPU-only stack (no CUDA required for the current phase).

## Development Setup

Once `requirements.txt` is created, install with:
```
pip install -r requirements.txt
```

Run tests:
```
pytest tests/
```

Run a single test file:
```
pytest tests/test_feature_matching.py
```

## Pipeline Architecture

Data flows linearly through one module per stage:

```
data/raw/  (read-only: original video/images)
    ↓
pipeline/extract_frames.py     → data/processed/  (cv2.VideoCapture)
    ↓
pipeline/feature_extraction.py → keypoints + 128-dim SIFT descriptors per image
    ↓
pipeline/feature_matching.py   → matched keypoint pairs (FLANN + Lowe's ratio test)
    ↓
pipeline/sfm.py                → data/colmap_workspace/  (pycolmap incremental SfM + bundle adjustment)
    ↓
pipeline/point_cloud.py        → Open3D PointCloud object (load, filter, visualize sparse cloud)
    ↓
pipeline/localize.py           → 4×4 camera pose matrix (hloc: coarse retrieval → fine matching → PnP)
```

Shared helpers live in `utils/`: `image_utils.py` (resize/undistort), `colmap_io.py` (COLMAP binary format I/O), `visualization.py` (keypoints, matches, reprojection plots).

## Technology Stack

| Layer | Library | Notes |
|---|---|---|
| Feature detection | OpenCV SIFT | Upgrade path to SuperPoint via hloc |
| Feature matching | OpenCV FLANN | Upgrade path to LightGlue |
| SfM | pycolmap + hloc | hloc enables hot-swapping classical/learned features |
| Point cloud | Open3D | Load, filter, visualize COLMAP sparse output |
| Localization | hloc | Hierarchical: NetVLAD retrieval + fine matching + PnP |
| Visualization | Open3D + Matplotlib | 3D clouds in Open3D, 2D debug in Matplotlib |

GPU-dependent alternatives (NeRF, 3DGS, real-time SuperPoint/LightGlue) are deferred — they require CUDA.

## Conventions

- All functions take explicit inputs and return explicit outputs — no global state.
- All non-obvious lines have inline comments; each module has a module-level docstring.
- `data/raw/` is read-only. Pipeline writes only to `data/processed/` and `data/colmap_workspace/`.
- `project_structure.md` is the authoritative codebase map — consult it when navigating or adding files.
