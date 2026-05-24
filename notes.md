# Project Notes

## Stack Decisions

| Layer | Library | Rationale |
|---|---|---|
| Feature detection/description | OpenCV SIFT (→ SuperPoint later) | CPU-compatible, well-documented math, clear upgrade path to learned features via hloc |
| Feature matching | OpenCV FLANN (→ LightGlue later) | Fast approximate nearest-neighbor for SIFT; LightGlue is the learned alternative |
| SfM pipeline | pycolmap + hloc | Incremental SfM with inspectable stages; hloc enables hot-swapping classical/learned features |
| Point cloud I/O and processing | Open3D | Python-native, CPU-compatible, full-featured, good docs |
| Localization | hloc | Hierarchical: coarse retrieval + fine matching + PnP pose solving |
| Visualization | Open3D + Matplotlib | 3D point clouds in Open3D, 2D debug plots in Matplotlib |

**Not in current stack (GPU required):**
- NeRF (instant-ngp, nerfstudio): needs CUDA, Colab path available
- 3D Gaussian Splatting: needs CUDA, Colab path available
- SuperPoint/LightGlue real-time: CPU-feasible for small offline jobs only

## Algorithm Understanding

*(To be filled as we learn — summaries in plain language)*

### Feature Detection
- SIFT builds a scale-space pyramid using Difference-of-Gaussians to find scale-invariant keypoints, then describes each with a 128-dim histogram of gradient orientations in a 4x4 grid around the keypoint.
- "Scale-invariant" means the same physical point on an object gets detected whether the camera is close or far.

### Structure-from-Motion
- Takes N images with known feature correspondences and recovers: (1) camera poses [R|t] for each image, (2) 3D positions of matched points.
- Incremental SfM: start with an image pair, triangulate initial points, add images one at a time using PnP, periodically run bundle adjustment to reduce accumulated error.
- Bundle adjustment: jointly optimizes all camera poses and 3D point positions by minimizing reprojection error (how far projected 3D points land from observed 2D keypoints).

## Pipeline Architecture
Raw video/images (Samsung S21 FE)

↓

[extract_frames.py] Frame extraction + resizing

↓

[feature_extraction.py] SIFT keypoints + descriptors per image

↓

[feature_matching.py] FLANN matching + Lowe's ratio test

↓

[sfm.py] pycolmap: geometric verification → incremental SfM → bundle adjustment

↓

[point_cloud.py] Open3D: load sparse cloud, filter, visualize

↓

[localize.py] hloc: query image → matched features → PnP → camera pose


## Experiments & Results

*(Empty — project just started)*

## Open Questions

- How many images are needed for a reliable reconstruction of a single large statue?
- Will SIFT handle leaf texture well, or is this a case where learned features will be needed from the start?
- What's the right image capture strategy for a statue — orbit? Multiple heights?
- hloc coarse retrieval uses NetVLAD by default — is there a lighter CPU alternative?

## Session Log

- **Session 1:** Defined project scope (outdoor statue → point cloud → localization). Made stack decisions. Designed folder structure. Created initial notes.md. Next: install dependencies and run SIFT on a test image pair.

- **Session 2 (Milestones 0–3 + visualization):**

  **Environment (Milestone 0)**
  - Python 3.13.2 on Windows — `open3d` has no 3.13 wheels on PyPI (any version); excluded from requirements.txt entirely. Will need a Python 3.11 venv or source build at Milestone 3+ when open3d becomes load-bearing.
  - Dropped `numpy==1.26.4` (open3d dependency) and bumped to `numpy==2.1.3`. Upgraded `pycolmap` to 3.13.0 (last 3.x before 4.x API churn; has 3.13 wheels).
  - `hloc` excluded for now (GitHub install, deferred to Milestone 5).
  - Final stack: `opencv-contrib-python==4.10.0.84`, `numpy==2.1.3`, `matplotlib==3.9.2`, `pycolmap==3.13.0`, `pytest==8.3.3`, `plotly==6.7.0`.
  - `notebooks/explore.ipynb` confirmed working: SIFT keypoints visible on statue with varied sizes (scale-space detection working).

  **Frame extraction (Milestone 1)**
  - `pipeline/extract_frames.py` — evenly-spaced frame selection via `np.linspace`, long-edge resize with `cv2.INTER_AREA`, JPEG quality 95, graceful clamping when target > video length.
  - Added `filename_prefix` parameter after discovering user has 4 videos: prevents frame overwrites when all videos extract to the same directory (`vid1_000000.jpg`, `vid2_000000.jpg`, …).
  - User has 4 videos of a 12m outdoor statue, filmed at ~10–15m distance.

  **Feature extraction & matching (Milestone 2)**
  - `pipeline/feature_extraction.py` — `extract_sift_features` returns `(N,2)` float32 keypoints_xy and `(N,128)` float32 descriptors; empty-array edge case handled cleanly.
  - `pipeline/feature_matching.py` — `match_descriptors_flann` with Lowe ratio test (default 0.75); guards empty/single-row inputs that crash FLANN.
  - `utils/visualization.py` — `draw_matches` saves side-by-side JPEG with match lines.
  - Visual check: many parallel match lines between adjacent frames with a small number of outliers — expected and fine; RANSAC inside COLMAP discards them.

  **Sparse reconstruction (Milestone 3)**
  - `pipeline/sfm.py` — `run_sfm` wraps `pycolmap.extract_features` → `match_exhaustive` / `match_sequential` → `incremental_mapping`. CPU-only flags set explicitly (`use_gpu=False`).
  - `pipeline/point_cloud.py` — `load_and_visualize` saves a matplotlib 3D scatter PNG; uses `matplotlib.figure.Figure` (not `plt.figure`) to avoid Tk GUI issues in headless/test environments.
  - **Result:** 300/300 frames registered, 124,758 3D points. Angular coverage 359°.
  - **Bugs found and fixed:**
    - `run_sfm` originally selected the best model from the in-memory dict returned by `incremental_mapping`. In pycolmap 3.x the dict key does not reliably match the on-disk directory name — `sparse/0/` had the full 300-image model but `best_index` resolved to `sparse/1/` (the 2-image seed). Fix: scan output directories on disk after completion and pick the one with the most registered images.
    - `ndarray.ptp()` removed in NumPy 2.0; replaced with `np.ptp()`.
    - Windows console `cp1252` encoding error on `→` in print strings; replaced with `->`.
    - `matplotlib.figure.Figure` used throughout (not `plt.figure`) to avoid `_tkinter.TclError` in pytest and SSH sessions.
    - pycolmap 3.x `Image.cam_from_world` is read-only; synthetic test reconstructions now use COLMAP text format written directly to disk.

  **Visualization additions**
  - `utils/visualization.py::save_rotation_gif` — 72-frame 360° rotating GIF using `FuncAnimation` + `PillowWriter`; `zoom` parameter controls how tightly the view frames the cloud.
  - `utils/visualization.py::save_interactive_html` — self-contained Plotly WebGL HTML viewer; full rotation/zoom/pan in browser, works offline, handles 100K+ points.

  **Reconstruction quality (qualitative)**
  - 100% registration rate is excellent. 359° angular coverage confirmed.
  - Reprojection error and track length not yet measured (Milestone 4).
  - One CHOLMOD warning during bundle adjustment ("Matrix not positive definite") — did not prevent convergence; 300 images registered successfully.
  - Exhaustive matching on 300 images took ~9 hours CPU. For future re-runs use `matcher_config="sequential"` with `overlap=20` — achieved 100% registration so sequential coverage is sufficient.

  **Next: Milestone 4** — `pipeline/sfm_diagnostics.py` with reprojection error, track length, registration fraction; reprojection error histogram; camera trajectory plot.