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