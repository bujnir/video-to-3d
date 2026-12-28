# Handoff: guided filming for video-to-3d

Written 2026-12-24 from a Claude chat (mobile app) so a Claude Code session can continue.
Repo: `bujnir/video-to-3d` (reviewed at commit `d0eba45`).
Brain: collection `projects.vid_to_3d`, memories 353 (repo review) and 354 (guided filming status).

## Goal

Nir wants to map a room and build 3D models from phone video. He wants **guided filming**: the capture
app tells him, while filming, whether he has covered the room well enough for the pipeline to run.

Phone: Sony Xperia 5 IV (Android, no LiDAR). It is on Google's ARCore supported list. Depth API support
on this model is confirmed working (see the test result below).

## Where things stand

- `capture-test/index.html` ("AR capture check", ar-capture-test v2) is a single self-contained WebXR test page.
  If AR does not start it retries simpler setups and reports why.
- Hosted with GitHub Pages: https://bujnir.github.io/video-to-3d/capture-test/
  Pages serves the `gh-pages` branch, which holds only the capture pages. Changes on `main` do not appear
  there until they are copied to that branch.
- **It ran on the Xperia 5 IV on 2026-12-24 (Chrome 159). WebXR is good enough for guided filming:**

  | Check | Result |
  | --- | --- |
  | Camera frames in AR | 823 x 1920 px, readable (only a 206 x 480 copy was read back) |
  | Movement | 3.02 m path in metres, floor-level space, phone height 1.63 m |
  | Tracking | 215 of 338 frames had a pose; when the gaps happened was not recorded |
  | Depth | 160 x 90, on 213 frames |
  | Hit-test / planes / DOM overlay | 201 frames / 2 planes / yes |

- Gotcha: the first tries failed within 15 ms with "The specified session configuration is not supported".
  Chrome uses that text for every failure, including a denied permission. It worked after going through Chrome's
  Site settings > Augmented reality and a force stop of Chrome (which of the two fixed it is not known).

## Next steps

1. Done: room recorder, `capture/index.html` (live at https://bujnir.github.io/video-to-3d/capture/), with corner and
   ceiling marks. Its .zip holds the photos and `capture.json` (camera path, lens values, marks).
2. Done 2026-12-28: first real recording (233 photos, 128 s, tracking lost for 0.05 s). COLMAP on the photos alone placed
   61 of 233 in 7 pieces; `2_camera_poses/sfm_from_path.py`, which starts from the phone path, placed 226 in one piece
   (0.74 px, cameras moved 3 cm from the phone path, median). Photos were soft in evening light. Next: train the full model.
3. If the 3D result is good, add the floor-plan coverage view and build it into the Flask app (`app/server.py`).
   If not, use the AR session for guidance only and film normal video on a second pass, or go native (ARCore, Kotlin).
4. Done: `app/pipeline.py` uses the camera path when the .zip has one, and falls back to photos alone if it fails.
   Gravity is only kept in the camera model (`cameras/`); the later steps still find "up" themselves.

## Repo review: suggested improvements (Claude's suggestions, none decided yet)

1. **Real scale and gravity.** Outputs are in relative units; the test run shows a 4.8 degree floor
   tilt (`5_shapes/output/blocks_stats.json`). Option: a printed ArUco/AprilTag marker of known size.
2. **Mesh from a surface-aware splat.** `4_surface/splat_to_mesh.py` z-buffers ordinary 3DGS
   Gaussians and leaves holes. gsplat 1.4.0 (already pinned in `train_job.sh`) ships
   `simple_trainer_2dgs.py`.
3. **Camera poses on plain walls.** SIFT + exhaustive matching took 301 s of about 6 CPU minutes.
   Option: ALIKED + LightGlue on the GPU pod, VGGT as fallback (check licences; MASt3R is
   non-commercial).
4. **Frames.** 1000 px default width is low (try 1600); pick the sharpest frame per time window;
   use the `OPENCV` camera model instead of `SIMPLE_RADIAL`.
5. **Training settings.** `pose_opt`, `antialiased`, `app_opt` are off; MCMC strategy caps Gaussian count.
6. **Repo hygiene.** 142 MB of committed outputs; unpinned `requirements.txt` whose comment points to
   a missing `job3.sh` (the file is `train_job.sh`); README links `../context/PROJECT_CONTEXT.md`
   outside the repo; no tests or CI.
