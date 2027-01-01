# Video to 3D: the room-modelling pipeline

Everything for turning a video (or photos) of a room into 3D models, with our results on a test room.

- **Live demo page:** https://claude.ai/artifact/3a3w7dhJnJPhaDADsRnjqD (the same page is in `viewer/`)
- **Test data:** 104 photos of the Mip-NeRF 360 "room" scene (handheld camera, not a drone)

```
video ──► 1 frames ──► 2 camera poses ──► 3 Gaussian splat ──► 4 smooth surface ──► 5 shapes (SketchUp style)
          (CPU)        (CPU, COLMAP)      (GPU, RunPod)        (CPU)            │    (CPU)
                                                                                 └──► 6 features: CCTV cameras, ... (OWLv2 on the GPU pod, placed in 3D on CPU)
```

## Quick start: the app (Docker)

Pick a video, paste a RunPod key, get everything back. Tested end to end with a 26-second room video: about 27 minutes on a 2-core machine (faster on a normal PC) and about $0.15 of GPU time at Preview quality.

1. Install [Docker Desktop](https://www.docker.com/products/docker-desktop/) and start it.
2. Double-click `start.bat` (Windows) or run `./start.sh` (macOS/Linux). The first start builds the image (about 5 minutes, 3 GB); later starts take seconds.
3. Your browser opens http://localhost:8080. Choose the video, paste your RunPod API key, press **Start**.
4. Watch the steps tick off (typically 15–30 minutes). When it's done: **Open the 3D viewer** or **Download all files (.zip)**.
   If a run stops (no GPU free, network hiccup), press **Retry from the failed step**: finished steps are kept, so only the rest runs again.

The key is used for that run only: it is passed to the pipeline in memory and sent only to RunPod's API, never saved or logged. To avoid typing it every time, put `RUNPOD_API_KEY=...` in a `.env` file next to `docker-compose.yml` (git ignores it). The GPU pod is always shut down at the end, also when you press **Cancel** or stop the app. Results stay in `runs/` next to this file. Stop the app with `docker compose down`.

What you get (in `runs/<run>/output/` and in the zip):

| Folder | Files |
| --- | --- |
| `viewer/` | `index.html`: photo-real model, smooth surface and shapes-over-photo, all interactive |
| `splat/` | `room.splat`, `room.ply` (standard 3D Gaussian Splatting), `flythrough.mp4`, quality renders |
| `surface/` | `surface_topography.glb` (height colours), `surface.obj`, `surface_full.ply` |
| `shapes/` | `shapes.dae` (SketchUp), `shapes.glb`, `shapes.obj`, `shapes_plan.png`, `shapes.json` |
| `features/` | `features.csv` (one row per CCTV camera or other feature: room position, height, photos, score), `features.json`, `thumbs/`, `detections_2d.json` |
| `cameras/` | `colmap/` (COLMAP model), `points.ply` (sparse point cloud), `cameras.json` |
| top level | `report.json` (stats, timings, GPU cost), `README.txt`, `logs/` |

Without Docker, the same in one command: `pip install -r requirements.txt flask`, then
`RUNPOD_API_KEY=... python app/pipeline.py my_room.mp4 --out runs/my_room` (or `python app/server.py` for the web app).

**On the team's AWS GPU workstation instead of RunPod** (the gpu-compute setup; you need the `gpu` command set up once, see its ONBOARDING.md): run `gpu login` (MFA code, valid 12 h), then `python app/pipeline.py my_room.mp4 --out runs/my_room --gpu aws` (or set `GPU_BACKEND=aws`). It starts the workstation, runs the same GPU job over `ssh gpu`, and stops it again afterwards unless it was already running. No RunPod key is needed. The job runs in the same Docker image as on RunPod, because the workstation has no CUDA compiler and its own Python (`/opt/pytorch`) should stay untouched. The first run on a workstation downloads that image (~10 GB, 3 min), compiles gsplat's CUDA code (~10 min) and installs the detector's environment; all of that is kept in `~/v2d` and Docker, so later runs start training straight away. On the L4 (g6.xlarge) 15,000 steps took 9 min (PSNR 28.3 on the test room), against 7.5 min on RunPod's RTX 4090; the whole test run was 39 min and about $0.22 of GPU time. This works from a normal command line, not from inside the Docker app.

**Fuller walls and floors (optional, needs `--gpu aws`):** the normal surface is built from the trained model, which has little to work with on plain walls. These two options measure a distance map for every photo on the GPU and build the surface from those instead. On our test room, the share of each photo's view with a surface behind it went from 23% to about 87% with either one.

- `--surface mapanything`: [MapAnything](https://github.com/facebookresearch/map-anything), using its Apache-2.0 weights (`facebook/map-anything-apache`). The plain `facebook/map-anything` weights are non-commercial, so do not swap them in.
- `--surface dmap`: [DMap](https://github.com/cvg/dmap). **Non-commercial use only:** its code is Apache-2.0, but the model weights it uses here (Pi4 and DMap's matcher) are CC BY-NC 4.0.

Each adds a few minutes of GPU time, and more the first time, when it is installed. If it fails, the pipeline builds the normal surface. To redo the surface of a finished run that was made with `--keep-work`: the same command with `--resume --keep-work --gpu aws --surface mapanything`. The licences of the other tools in the pipeline have not been reviewed for commercial use.

**Fewer clouds in the air (optional, together with one of the two options above):** on blank walls the training often paints the wall in mid-air, close to the camera. That looks right from where the photos were taken and like a cloud from everywhere else.

- `--clean`: also makes `splat/room_clean.splat`, without the splats the distance maps show to be in empty space, and with photo colours on the measured walls and floor. The viewer gets a switch; the trained model is always kept. CPU only, about half a minute, and it works on a finished run with `--resume --keep-work`. It is clearer to walk around in, but matches the photos less well from the spots they were taken from (on our room 20.4 instead of 27.2 dB, average of 9 photos), and thin furniture edges can go too.
- `--guided`: measures the distances before the training and uses them as extra starting points and as a check (gsplat's depth loss), to keep the clouds from forming. On our room (AWS L4, one run) the match to unseen photos went from 25.1 to 27.8 dB (better on 19 of 29 photos; three photos make up much of the gain) and training took about half as long again. It does not remove the clouds by itself: use it together with `--clean`. If the distances cannot be used, it trains the normal way. It needs a new training, so use a new output folder.

## Folder layout

| Folder | Code | Output |
| --- | --- | --- |
| `1_frames/` | `video_to_frames.py` (video → sharp frames), `download_data.py` (test photos instead), `viz_features.py` (step pictures for the page) | frames go to `work/img` |
| `2_camera_poses/` | `sfm.py` (COLMAP: where each photo was taken + sparse 3D points), `sfm_from_path.py` (same for a room recorder .zip: starts from the phone's AR path, result in metres), `export.py` (point cloud for the page) | `output/sparse_model/` (COLMAP model), `output/log.json` |
| `3_gaussian_splat/` | `pack_for_gpu.py` (photos + COLMAP model → upload package, viewer cameras), `run_pod.py` (rent GPU, train, download, delete pod), `run_aws.py` (same on the AWS workstation), `run_dense.py` + `mapanything_job.sh`, `mapanything_depth.py`, `dmap_job.sh` (optional distance maps), `distances_for_training.py` (for `--guided`), `pod_server.py`, `train_job.sh`, `ckpt_to_web.py`, `ckpt_to_splat.py`, `splat_to_ply.py`, `gs_normalize.py` | `output/` (held-out comparison renders, quality stats, fly-through video, settings) |
| `4_surface/` | `splat_to_mesh.py` (depth fusion → smooth mesh), `depth_to_mesh.py` (same from MapAnything's or DMap's distance maps), `clean_splat.py` (for `--clean`), `mesh_to_web.py`, `export_desktop.py` | `output/room_surface_topography.glb` (height colours), `room_surface.obj`, `room_surface_full.ply`, previews |
| `5_shapes/` | `blockout.py` (floor plane + walls + furniture boxes) | `output/room_blocks.dae` (SketchUp), `.glb`, `.obj`, `blocks.json`, plan image |
| `6_features/` | `features.json` (what to look for: CCTV cameras by default), `detect.py` (text-prompt detector on every frame), `locate.py` (2D finds → 3D markers on the surface, merged across photos) | in the run's `features/` folder |
| `viewer/` | `index.html` (the demo page for the test room), `splat_viewer.js`, `screenshot_viewer.js` | all data files the page loads |
| `app/` | `pipeline.py` (all steps in one command), `server.py` (the web app), `viewer_template.html` (results page) | |
| `archive/` | earlier README and a downloaded copy of an older page version (local only, not in git) | |

`work/` and `runs/` (created when you run the steps) hold frames and intermediate files; git ignores them, as well as the API key file `.env`.

## Results on the test room

| Step | Result | Time / cost |
| --- | --- | --- |
| 2 Camera poses | 104 of 104 photos solved, 17,524 points, 0.52 px average error | ~6 min on 2 CPU cores |
| 3 Gaussian splat | 1,023,804 Gaussians; PSNR 27.9 dB, SSIM 0.867 on 13 photos it never saw (published: ~31 dB with all photos and 2x training) | 7.5 min on an RTX 4090, ~$0.45 |
| 4 Smooth surface | 220,000 triangles, coloured by height | 3.8 min CPU |
| 5 Shapes | room shell + 63 boxes (sofa, armchair, tables with legs, cabinets) | seconds on CPU |

All models are in relative units: photos alone have no scale. Add one known distance, IMU data, or a depth/LiDAR sensor to get real measurements.
The exception is a .zip from the room recorder (`capture/`): its phone path gives the scale, and `report.json` has it as `metres_per_unit`.

## Running the steps one by one

`app/pipeline.py` runs exactly these commands; use them to rerun or tune a single step.

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
# ffmpeg is needed for video (macOS: brew install ffmpeg; Ubuntu: apt install ffmpeg)

# 1 + 2: frames and camera poses (CPU)
python 1_frames/video_to_frames.py my_room.mp4 work 2      # 2 frames per second
python 2_camera_poses/sfm.py work                          # add "sequential" for long videos

# 3: Gaussian splat on a rented GPU: cp .env.example .env and put your RunPod key in .env
python 3_gaussian_splat/pack_for_gpu.py work work/gpu_in   # upload package + viewer cameras
set -a; . ./.env; set +a
python 3_gaussian_splat/run_pod.py work/gpu_in/data.tgz work/gpu_out 15000 --features 6_features/features.json  # --features: also run 6a on the GPU
# or on the AWS workstation (after gpu login): python 3_gaussian_splat/run_aws.py work/gpu_in/data.tgz work/gpu_out 15000 --features 6_features/features.json
mkdir -p work/gpu_out/res && tar -xzf work/gpu_out/results.tgz -C work/gpu_out/res
gunzip -c work/gpu_out/res/room_full.splat.gz > work/gpu_out/res/room.splat
python 3_gaussian_splat/splat_to_ply.py work/gpu_out/res/room.splat work/room.ply

# 4: smooth surface (CPU)
DS=2 RMAX=2 MINW=2 SMAX=0.08 EDGE=0.08 SMOOTH=40 \
  python 4_surface/splat_to_mesh.py work/gpu_out/res/room.splat work/gpu_in/splat_view.json work/mesh 0.011
mkdir -p work/web && python 4_surface/mesh_to_web.py work/mesh/mesh.ply work/web 220000 work/gpu_in/splat_view.json

# 5: shapes (CPU), then desktop copies of the surface in the same coordinates
python 5_shapes/blockout.py work/web/room_mesh.b64.txt work/gpu_in/splat_view.json work/shapes
python 4_surface/export_desktop.py work/web work/gpu_in/splat_view.json work/shapes/room_frame.json
```

```bash
# 6: features: CCTV cameras by default, see 6_features/features.json
# 6a detect: already done on the GPU if run_pod.py / run_aws.py had --features (work/gpu_out/res/features/detections_2d.json);
#    otherwise run it here (CPU, or GPU if there is one)
python 6_features/detect.py work/img work/gpu_in/splat_view.json work/features --draw
python 6_features/locate.py work/features/detections_2d.json work/gpu_in/splat_view.json work/mesh/mesh.ply work/img work/features work/shapes/blocks.json
```

### Finding CCTV cameras and other features (step 6)

- **Detector:** OWLv2 (`google/owlv2-base-patch16-ensemble`, Apache 2.0) through Hugging Face transformers. It matches text prompts, so there is no training and no labelled data. Ultralytics YOLO was not used: it has no CCTV class and its AGPL licence needs a paid licence for commercial use.
- **Add a feature:** add an entry to `6_features/features.json` (name, a few prompt wordings, threshold, colour). Example: `{"name": "Smoke detector", "prompts": ["a smoke detector on the ceiling"], "threshold": 0.2, "min_views": 2, "colour": "#7048E8"}`. Pass another file with `--features`, or skip the step with `--no-features`.
- **From 2D to 3D:** each box is projected from its photo's camera onto the smooth surface (step 4). Finds of the same feature that land together are one object. An object counts when at least `min_views` photos found it and at least `min_ratio` (default 25%) of the photos that can see that spot found it, which removes most one-frame false alarms.
- **Tuning:** if real CCTV cameras are missed, lower `threshold` (e.g. 0.12) or add wordings that match your cameras ("a white dome camera", "a black PTZ camera"). `--draw` saves each frame with boxes in `annotated/` to check what the detector saw. Rejected candidates and why are listed in `features.json` under `rejected`.
- **Where it runs:** the detector runs on the GPU machine (RunPod or AWS) straight after training (up to 300 photos, well under a second each; on RunPod plus ~2 min to install a newer PyTorch next to the one gsplat uses, since the detector needs transformers 5). Placing the finds in 3D needs the surface from step 4, so that part runs on the CPU afterwards. If detection on the pod fails, training results still come back and the pipeline runs the detector on the CPU instead (about 10 s per photo on 16 cores, at most 100 photos). It also does that when the feature list was changed after the GPU run, e.g. with `--resume`. The model (~600 MB) is downloaded each time on the pod and once on the CPU.
- **Test-room result** (with test prompts, since the room has no CCTV): no CCTV false alarms; the 4 speakers, the TV and the carafe found as confident objects, each in 33–62 photos, plus 7 weaker "please check" candidates (mostly look-alikes such as a metronome).
- **Later:** once real scans give enough examples, a fast detector (YOLOX or RT-DETR, Apache 2.0) can be trained for the most common features.

The demo page for the test room is in `viewer/` (`cd viewer && python -m http.server 8000`, then open http://localhost:8000). `1_frames/viz_features.py` and `2_camera_poses/export.py` make the extra pictures and point cloud used only by that demo page.

### Capture tips (from the test)
- Move slowly; motion blur is the main cause of failed matches.
- 70–80% overlap between neighbouring frames. With every 6th test photo only 29 of 52 joined; with every 3rd, all 104 did.
- Good light and visual detail. Plain white walls give almost no features.
- Don't only spin in place: the camera must also move (e.g. two heights).

## Opening the files

- **SketchUp:** File → Import → `5_shapes/output/room_blocks.dae`.
- **Blender:** File → Import → glTF (`.glb`) for both `room_blocks.glb` and `room_surface_topography.glb`; they share coordinates and line up.
- **Quick look on Windows:** double-click a `.glb` (3D Viewer), or drag it onto https://gltf-viewer.donmccurdy.com.
- **Splat:** the full `.splat` file (33 MB) was sent in the chat, as it's too big for the folder sync. Open it at https://superspl.at/editor.

## Notes and limits

- **RunPod:** use SECURE cloud (two community pods had broken CUDA drivers); `run_pod.py` always deletes the pod at the end.
- **Speed-up plan for step 3:** prebuilt Docker image (saves ~4 min of setup), GPU matching for video, 7k-step previews. Target ~5 min per room.
- **Surface:** holes remain where the photos saw little (behind furniture, window area). Open3D's TSDF returned empty meshes in our environment, so the fusion is plain NumPy.
- **Shapes:** furniture is fitted as axis-aligned boxes; anything taller than 80% of the wall height counts as wall. Objects with floor visible underneath become tables (top + 4 legs).

## Data credit and licenses

Test photos: Mip-NeRF 360 "room" (Barron et al.), from the `nvs-bench/mipnerf360` copy on Hugging Face.

All tools allow commercial use: pycolmap/COLMAP (BSD), gsplat (Apache 2.0), OWLv2 model and transformers (Apache 2.0), PyTorch (BSD), fused-ssim (MIT), Open3D (MIT), trimesh (MIT), scikit-image (BSD), three.js (MIT), Pillow (HPND), NumPy/SciPy (BSD), ffmpeg (LGPL/GPL, run as a separate program). See `../context/PROJECT_CONTEXT.md` section 6.
