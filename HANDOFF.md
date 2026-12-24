# Handoff: guided filming for video-to-3d

Written 2026-12-24 from a Claude chat (mobile app) so a Claude Code session can continue.
Repo: `bujnir/video-to-3d` (reviewed at commit `d0eba45`).
Brain: collection `projects.vid_to_3d`, memories 353 (repo review) and 354 (guided filming status).

## Goal

Nir wants to map a room and build 3D models from phone video. He wants **guided filming**: the capture
app tells him, while filming, whether he has covered the room well enough for the pipeline to run.

Phone: Sony Xperia 5 IV (Android, no LiDAR). It is on Google's ARCore supported list. Depth API support
on this model is not confirmed.

## Where things stand

- `capture-test/index.html` ("AR capture check", ar-capture-test v1) is a single self-contained WebXR test page.
  It runs a 12-second `immersive-ar` session and reports: position tracking, distance moved, camera
  frame size and whether frames can be read back, depth, hit-test, plane detection, DOM overlay.
  Results appear as JSON with a Copy button.
- The page was **syntax-checked only**. It has never run on a real device.
- It is in the repo at `capture-test/index.html` but **not hosted anywhere yet**. It must be opened directly over https
  (WebXR does not work inside a sandboxed frame, so a claude.ai artifact cannot run it).

## Next steps

1. Host `capture-test/index.html` over https
   (GitHub Pages on the public repo, or a bujanover.com subdomain as was done for ktav).
   Hosting is not yet decided by Nir.
2. Nir opens it in Chrome on the Xperia, runs the test, and pastes the JSON back.
3. Decide the design from that result:
   - Camera frames readable at good resolution (long side 1600 px or more) and tracking solid:
     build the guided capture as a WebXR page in the Flask app (`app/server.py`), with a floor-plan
     coverage view, "slow down" and "tracking lost" warnings, and a saved camera path.
   - Frames too small or unreadable: use the AR session for guidance only and record normal video
     on a second pass, or move to a native ARCore app (Kotlin).
4. Feed the saved camera path into the pipeline for scale, gravity and COLMAP pose priors
   (this also covers item 1 of the review list below).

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

## Prompt to start the Claude Code session

> Read HANDOFF.md and brain memories 353 and 354 in projects.vid_to_3d. Set up https hosting for
> capture-test/index.html and tell me the URL to open on my Xperia 5 IV.
