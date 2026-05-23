# Project Plan

Step-by-step roadmap for building the SfM + localization pipeline.
Target subject: **statue (closed-loop video)** first. Tree comes later.

This plan is designed to be executed in chunks with Claude Code.
Each milestone has: a goal, a concrete deliverable, a definition of done,
and a "stop and inspect" checkpoint before moving on.

---

## Guiding principles

1. **Walk before running.** Every milestone produces something inspectable
   (an image, a number, a 3D viewer window) before we add the next layer.
2. **Classical first, learned second.** We build the classical SIFT + FLANN
   path end to end, then swap in learned features (SuperPoint + LightGlue)
   as a controlled comparison. This is *the* learning payoff of the project.
3. **hloc is the orchestration layer from day one.** It supports both
   classical and learned features behind the same API, so we don't rewrite
   when we upgrade.
4. **Inspect at every stage.** SfM fails silently in dozens of ways.
   Save debug visualizations from every stage (keypoints, matches, sparse
   cloud, reprojection error histograms).
5. **No CUDA assumed.** Every step must work on the i7 CPU. Flag GPU-only
   steps explicitly and provide a Colab fallback.

---

## Milestone 0 — Environment & sanity (½ day)

**Goal:** A working Python environment with all dependencies installed,
verified by running SIFT on one frame and viewing the output.

**Tasks:**
- [ ] Create `requirements.txt` with pinned versions:
  `opencv-contrib-python`, `numpy`, `matplotlib`, `open3d`, `pycolmap`,
  `hloc` (from GitHub), `pytest`. Pin everything — SfM stacks drift fast.
- [ ] Create conda or venv environment.
- [ ] Write `tests/test_environment.py`: imports every library, prints version.
- [ ] Drop one frame from your statue video into `data/raw/`.
- [ ] Write `notebooks/explore.ipynb`: load image, run SIFT, draw keypoints,
      display. This is the "hello world" of the project.

**Definition of done:** You can see SIFT keypoints overlaid on a frame of
your statue, in a notebook, on your laptop, with no GPU.

**Checkpoint:** Are the keypoints landing on textured parts of the statue
(eyes, folds, edges)? If they cluster only on the background, the capture
or lighting needs adjustment before we go further.

---

## Milestone 1 — Frame extraction (½ day)

**Goal:** Convert your statue video into a clean set of frames suitable
for SfM.

**Why this is non-trivial:** SfM does not want every video frame. Adjacent
frames are nearly identical — they add compute cost and no information.
We want frames that are far enough apart to give the SfM solver good
*parallax* (different viewpoints of the same point), but close enough that
features still match between consecutive frames.

**Rule of thumb:** for a closed-loop walk around a subject, 60–150 frames
total is usually right. More for complex shapes, fewer for simple ones.

**Tasks:**
- [ ] Implement `pipeline/extract_frames.py` with signature:
  ```python
  def extract_frames(
      video_path: Path,
      output_dir: Path,
      target_frame_count: int = 100,
      resize_long_edge: int = 1600,
  ) -> list[Path]:
      """Extract `target_frame_count` evenly-spaced frames from video,
      resize so the long edge is `resize_long_edge` pixels, save as JPEG.
      Returns list of output paths."""
  ```
- [ ] Write `tests/test_extract_frames.py`: verifies frame count, image
      dimensions, file existence.
- [ ] Run on your statue video. Inspect 5 random frames manually.

**Definition of done:** `data/processed/frames/` contains ~100 sharp,
correctly-oriented, evenly-spaced frames of the statue from your video.

**Checkpoint:** Look at the frames. Reject this milestone if:
- Any frame is heavily motion-blurred (you walked too fast)
- The statue is off-frame in many shots
- Lighting changes dramatically (cloud cover changed mid-capture)
- The loop is not actually closed (last frame ≠ first viewpoint)

If any of these fail, **recapture before continuing**. SfM cannot fix
a bad capture.

---

## Milestone 2 — Feature extraction & matching, classical path (1 day)

**Goal:** For every pair of frames, get a list of matched 2D points.
Visualize matches between two adjacent frames to confirm they look right.

**Math intuition (we'll go deeper in chat):** SIFT finds points that are
distinctive at multiple scales (using a Difference-of-Gaussians pyramid)
and describes each with a 128-dim vector of local gradient orientations.
Two points "match" if their descriptors are nearest neighbors *and* that
nearest neighbor is meaningfully closer than the second-nearest — this is
Lowe's ratio test, which filters out ambiguous matches.

**Tasks:**
- [ ] Implement `pipeline/feature_extraction.py`:
  ```python
  def extract_sift_features(
      image_path: Path,
      max_features: int = 8000,
  ) -> tuple[np.ndarray, np.ndarray]:
      """Returns (keypoints_xy, descriptors).
      keypoints_xy: shape (N, 2), float32, pixel coordinates.
      descriptors: shape (N, 128), float32."""
  ```
- [ ] Implement `pipeline/feature_matching.py`:
  ```python
  def match_descriptors_flann(
      descriptors_a: np.ndarray,
      descriptors_b: np.ndarray,
      lowe_ratio: float = 0.75,
  ) -> np.ndarray:
      """Returns matched index pairs, shape (M, 2)."""
  ```
- [ ] Implement `utils/visualization.py::draw_matches` — saves a side-by-side
      image with matched keypoints connected by lines.
- [ ] Visualize matches between frame 0 and frame 5. Save to
      `data/debug/matches_0_5.jpg`.

**Definition of done:** You have a saved image showing dozens to hundreds
of correct matches between two frames of the statue. Lines should be
roughly parallel (camera moved laterally) — wildly crossing lines mean
many mismatches.

**Checkpoint:** Are matches concentrated on the statue, or are they all
on the background? If background-dominated, the statue may be
under-textured and we'll need to discuss alternative strategies before SfM.

---

## Milestone 3 — Sparse reconstruction with hloc + pycolmap (1–2 days)

**Goal:** A 3D sparse point cloud of the statue. This is the big one.

**What happens under the hood (we'll discuss in chat in detail):**
1. **Pairwise matching** across all (or selected) image pairs.
2. **Geometric verification** — for each match set, RANSAC fits a
   fundamental/essential matrix and discards matches inconsistent with
   any rigid camera motion.
3. **Initial pair selection** — pick two images with many matches and
   wide baseline. Triangulate first 3D points.
4. **Incremental registration** — for each new image, use PnP (Perspective-
   n-Point) to estimate its pose from already-triangulated points, then
   triangulate new points it sees.
5. **Bundle adjustment** — periodically, jointly optimize all camera poses
   and all 3D point positions to minimize reprojection error.

**Why hloc:** It wraps all of this. We pass a directory of images and a
config, and it produces a COLMAP-format reconstruction. The config string
is what we'll later swap from `sift+nn` to `superpoint+lightglue`.

**Tasks:**
- [ ] Implement `pipeline/sfm.py`:
  ```python
  def run_sfm(
      image_dir: Path,
      workspace_dir: Path,
      feature_config: str = "sift",        # later: "superpoint_aachen"
      matcher_config: str = "NN-ratio",     # later: "lightglue"
  ) -> Path:
      """Runs hloc pipeline: extract → match → SfM.
      Returns path to sparse model directory."""
  ```
- [ ] Run on your statue frames. Expect 10–60 minutes on your laptop.
- [ ] Implement `pipeline/point_cloud.py::load_and_visualize`:
      load sparse model, show in Open3D viewer.
- [ ] Save a screenshot of the result to `data/debug/sparse_cloud.png`.

**Definition of done:** An Open3D window pops up showing a recognizable
3D shape of your statue, with camera positions arranged in a rough circle
around it.

**Realistic expectation:** First attempt may produce:
- A reconstruction split into two disconnected pieces (loop didn't close)
- Cameras in a circle but no points in the middle (matches failed on the
  statue itself, succeeded on the background)
- Total garbage (something fundamentally wrong with feature matching)

If first run fails, the diagnostic flow is:
1. Check reprojection error stats from COLMAP logs.
2. Check how many images got registered (should be ≥80%).
3. Check pairwise match counts.
4. Recapture if matches are fundamentally too sparse.

**Checkpoint:** Spend time *looking* at the result before moving on.
Rotate it. Identify which part is the statue and which is background.
This is the first moment where the project feels real.

---

## Milestone 4 — Reconstruction quality analysis (½ day)

**Goal:** Quantify how good (or bad) the reconstruction is. Without
metrics, "looks ok" is meaningless.

**Tasks:**
- [ ] Implement `pipeline/sfm_diagnostics.py`:
  - Mean / median reprojection error in pixels (should be < 1.5 px).
  - Fraction of input images successfully registered.
  - Number of 3D points.
  - Mean track length (how many images see each point; should be ≥ 3.5).
- [ ] Implement `utils/visualization.py::plot_reprojection_error_histogram`.
- [ ] Implement `utils/visualization.py::plot_camera_trajectory` —
      Open3D scene with camera frustums + sparse cloud.

**Definition of done:** A short report (printed or saved to
`data/debug/recon_report.txt`) with all metrics, plus the trajectory plot.

**Checkpoint:** Read the numbers. If reprojection error > 2 px or
< 60% of images registered, we recapture or retune before continuing —
localization will not work on a bad map.

---

## Milestone 5 — Learned features comparison (1 day)

**Goal:** Swap SIFT+FLANN for SuperPoint+LightGlue and compare.
**This is the centerpiece learning moment of the project.**

**Why this matters:** SIFT is a 25-year-old hand-crafted descriptor.
SuperPoint is a CNN trained to detect repeatable keypoints. LightGlue
is a transformer-based matcher. They were designed to outperform
SIFT+NN on the exact failure cases SIFT struggles with: low texture,
viewpoint change, illumination change.

**CPU note:** SuperPoint and LightGlue *do* run on CPU for our frame
counts (~100 images). They will be slower than SIFT but tolerable
(estimated 2–5× slower on your hardware). If it's too slow, we have
two fallbacks: (a) run only the matching step on Colab GPU and download
results, (b) reduce image resolution.

**Tasks:**
- [ ] Re-run `pipeline/sfm.py` with `feature_config="superpoint_aachen"`,
      `matcher_config="lightglue"`. Output to a separate workspace.
- [ ] Re-run the diagnostics from Milestone 4.
- [ ] Write `notebooks/compare_classical_vs_learned.ipynb`:
      side-by-side metrics, side-by-side trajectories, side-by-side
      match visualizations on the same image pair.
- [ ] Update `notes.md` with what we learned: where did learned features
      win? Where (if anywhere) did classical hold up?

**Definition of done:** A clear, numerical, visual comparison of both
pipelines on the same input data.

---

## Milestone 6 — Query image localization (1 day)

**Goal:** Given a new photo of the statue (not in the training set),
recover the 6-DOF camera pose that took it.

**Math intuition:** With a 3D map and a new 2D image, localization is
PnP again — find 2D-3D correspondences, then solve for the pose that
projects the 3D points to those 2D locations. The hard part is the
*correspondences*: which 3D points does this new image see? hloc solves
this in two stages: (1) image retrieval (NetVLAD or similar) finds the
~10 map images most similar to the query, (2) match query to those map
images, then transitively to their 3D points.

**Tasks:**
- [ ] Capture 3–5 new photos of the statue from positions you didn't walk
      through during the original video. Save to `data/raw/query/`.
- [ ] Implement `pipeline/localize.py`:
  ```python
  def localize_image(
      query_image: Path,
      sfm_model_dir: Path,
      retrieval_config: str = "netvlad",
  ) -> np.ndarray:
      """Returns 4x4 camera-to-world transformation matrix."""
  ```
- [ ] Implement visualization: render the localized camera frustum
      inside the existing sparse cloud Open3D viewer.

**Definition of done:** A new query photo produces a camera pose, and
when visualized, the frustum sits in a position consistent with where
you actually stood to take the photo.

**Checkpoint:** Take 5 query photos. Localization should succeed on at
least 4. The one failure case is itself useful — examine why.

---

## Milestone 7 — Trajectory from video (½ day)

**Goal:** Given a *new* video walking around the statue, output a sequence
of camera poses over time.

**Tasks:**
- [ ] Reuse `extract_frames` on the new video.
- [ ] Call `localize_image` for each frame.
- [ ] Save trajectory as a CSV: frame_index, x, y, z, qw, qx, qy, qz.
- [ ] Visualize the trajectory as a connected line in the Open3D viewer.

**Definition of done:** A line in 3D showing the camera path,
overlaid on the statue cloud.

---

## Milestone 8 — Outdoor tree (deferred)

Only attempt this after Milestones 0–7 succeed on the statue.
Trees add: leaf texture (semi-repetitive), wind motion (non-rigid),
illumination changes (sun moving), and scale (much larger subject).

**Expected adaptations:**
- More frames (200–400) for adequate coverage of a larger object.
- Learned features (SuperPoint) likely required, not optional — SIFT
  struggles on leaves.
- Capture on an overcast day with no wind to start.

This is a separate planning session once we get there.

---

## Deferred GPU-only experiments (Colab path)

Once Milestone 7 is solid, these are interesting follow-ons that
require GPU. We'd run them on Colab using the same image set and
COLMAP poses as input:
- **NeRF (nerfstudio):** dense, view-dependent reconstruction.
- **3D Gaussian Splatting:** dense, real-time-renderable reconstruction.
- **Comparison:** sparse cloud (what we built) vs NeRF vs 3DGS on the
  same statue — visual and storage comparison.

These are entirely separate from the core pipeline; they consume its
output. They don't change what we build now.

---

## Working with Claude Code

Each milestone produces a clean specification (function signatures +
docstrings + definition of done) that can be handed to Claude Code
without our chat context. The pattern per milestone:

1. We discuss the algorithm and design in the project chat.
2. We agree on the spec (functions to implement, what they return).
3. The spec is copied into a Claude Code prompt with the relevant
   stub from `pipeline/` open.
4. Claude Code implements, we review here.
5. Update `notes.md` with what we learned.

---

## Status tracker

- [ ] Milestone 0 — Environment & sanity
- [ ] Milestone 1 — Frame extraction
- [ ] Milestone 2 — Feature extraction & matching (classical)
- [ ] Milestone 3 — Sparse reconstruction
- [ ] Milestone 4 — Reconstruction quality analysis
- [ ] Milestone 5 — Learned features comparison
- [ ] Milestone 6 — Query image localization
- [ ] Milestone 7 — Trajectory from video
- [ ] Milestone 8 — Outdoor tree (deferred)
