# Runs on the GPU machine: a RunPod pod (run_pod.py) or the team's AWS workstation (run_aws.py).
# Set by the caller: STEPS (default 15000), WS = work folder with data.tgz and the helper scripts
# (default /workspace, the RunPod layout). Installs are skipped when they are already there, so a
# persistent machine (AWS) only pays for them on the first run.
set -euo pipefail
WS="${WS:-/workspace}"; STEPS="${STEPS:-15000}"
# pip --user installs (the AWS run, so they persist in the work folder) put tools like ninja here
[ -n "${PYTHONUSERBASE:-}" ] && export PATH="$PYTHONUSERBASE/bin:$PATH"
# parallel CUDA compile jobs: ~4 GB of RAM each (the AWS g6.xlarge has 15 GB; 10 jobs ran out of memory)
MEM_GB=$(awk '/MemTotal/ {print int($2 / 1048576)}' /proc/meminfo)
J=$(( MEM_GB / 4 )); [ "$J" -lt 1 ] && J=1; [ "$J" -gt "$(nproc)" ] && J=$(nproc)
export MAX_JOBS="${MAX_JOBS:-$J}"
cd "$WS"; rm -rf data out results.tgz
python -c "import torch; assert torch.cuda.is_available(); print('cuda ok', torch.cuda.get_device_name(0), 'torch', torch.__version__)"
# compile the CUDA parts only for the GPU this machine actually has (faster than all architectures)
export TORCH_CUDA_ARCH_LIST="$(python -c "import torch; print('%d.%d' % torch.cuda.get_device_capability())")"
echo "== stage: setup (arch $TORCH_CUDA_ARCH_LIST)"
tar -xzf data.tgz; ls data/sparse/0; echo "images: $(ls data/images | wc -l)"
GS="${GS_DIR:-$WS/gs}"
if [ ! -f "$GS/.installed" ]; then
  # prebuilt wheel for the RunPod image (torch 2.4 + CUDA 12.4); anything else builds gsplat's CUDA code
  pip install -q "gsplat==1.4.0" --index-url https://docs.gsplat.studio/whl/pt24cu124 --extra-index-url https://pypi.org/simple || pip install -q "gsplat==1.4.0"
  rm -rf "$GS"; git clone -q --depth 1 --branch v1.4.0 https://github.com/nerfstudio-project/gsplat.git "$GS"
  grep -v fused-ssim "$GS/examples/requirements.txt" > "$GS/examples/req2.txt"
  pip install -q -r "$GS/examples/req2.txt"
  pip install -q --no-build-isolation "git+https://github.com/rahul-goel/fused-ssim@1272e21a282342e89537159e4bad508b19b34157"
  touch "$GS/.installed"
else
  echo "gsplat already installed"
fi
cd "$GS/examples"
echo "== stage: train ($STEPS steps)"
# FIXED_COLOURS=1: never switch on the view-dependent colour stages, so each splat has one colour. The web
# viewer and the .splat file only hold that one colour, so they then show exactly what was trained.
EXTRA=(); [ "${FIXED_COLOURS:-0}" = 1 ] && EXTRA=(--sh_degree_interval 1000000)
# dense.tgz (only with --guided): measured distances, as extra starting points and as a check while training
if [ -f "$WS/dense.tgz" ]; then
  echo "== stage: distances for the training"
  if python "$WS/distances_for_training.py" "$WS/data" "$WS/dense.tgz" "$GS/examples"; then EXTRA+=(--depth_loss --depth_lambda "${DEPTH_LAMBDA:-0.05}")
  else echo "GUIDE_FAILED: training without the distances"; rm -f "$WS/data/dense.npz"; fi
fi
START=$(date +%s)
python simple_trainer.py default --data_dir "$WS/data" --data_factor 1 --result_dir "$WS/out" \
  --max_steps "$STEPS" --eval_steps "$STEPS" --save_steps "$STEPS" --disable_viewer ${EXTRA[@]+"${EXTRA[@]}"}
echo "TRAIN_SECONDS $(( $(date +%s) - START ))" | tee "$WS/out/train_seconds.txt"
echo "== stage: convert"
CK=$(ls -t "$WS"/out/ckpts/*.pt | head -1)
python "$WS/ckpt_to_web.py" "$CK" "$WS/out/web" 2 0.005
python "$WS/ckpt_to_splat.py" "$CK" "$WS/out/room_full.splat" "$WS/out/room.ply" 0
gzip -1 -f "$WS/out/room_full.splat"
# step 6a (CCTV cameras and other features) while we have the GPU; only when the caller uploaded the
# detector. Never fails the job: if it breaks, the pipeline runs the detector on the CPU instead.
if [ -f "$WS/detect.py" ]; then
  echo "== stage: features"
  # OWLv2 also needs scipy. No torchvision on purpose: with it, transformers switches to another image
  # preprocessor, and the thresholds were tuned on the default (PIL) one.
  # the detector needs transformers 5, which needs PyTorch 2.6+. The RunPod image has 2.4 (kept for
  # gsplat's prebuilt wheel), so there it gets its own small environment; newer machines (AWS) use theirs.
  if python -c "import torch, sys; sys.exit(tuple(map(int, torch.__version__.split('+')[0].split('.')[:2])) < (2, 6))"; then
    PYD=python
  else
    PYD="$WS/detenv/bin/python"
    [ -x "$PYD" ] || { python -m venv "$WS/detenv" && PIP_USER=0 "$PYD" -m pip install -q "torch==2.6.0" --index-url https://download.pytorch.org/whl/cu124; }
  fi
  ( ("$PYD" -c "import transformers, scipy, sys; sys.exit(int(transformers.__version__.split('.')[0]) < 5)" 2>/dev/null \
       || PIP_USER=$([ "$PYD" = python ] && echo "${PIP_USER:-0}" || echo 0) "$PYD" -m pip install -q "transformers>=5,<6" pillow numpy scipy) \
    && "$PYD" "$WS/detect.py" "$WS/data/images" "$WS/splat_view.json" "$WS/out/features" \
         --config "$WS/features.json" --max-frames "${FEATURE_FRAMES:-300}" ) \
    || { echo "FEATURES_FAILED: the pipeline will find features on the CPU instead"; rm -rf "$WS/out/features"; }
fi
cd "$WS/out" && tar -czf "$WS/results.tgz" --exclude='ckpts' --exclude='room.ply' --exclude='tb' .
du -sh "$WS/results.tgz"
echo ALL_DONE
