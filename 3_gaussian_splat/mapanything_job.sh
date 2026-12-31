# MapAnything on the GPU machine: photos + our camera poses -> a distance map per photo (results.tgz, DMap's file format).
# Runs in the same Docker image as train_job.sh, started by run_dense.py; the current folder holds data.tgz and mapanything_depth.py.
# Everything it installs stays in this folder (own Python 3.12, PyTorch and model weights).
# LICENCE: code and the weights used here (facebook/map-anything-apache) are Apache-2.0. The plain facebook/map-anything
# weights are non-commercial: do not swap them in.
set -euo pipefail
MA=b9e220cd778b8559e8a868a553bc6890e684ae94; D=$PWD   # pinned: the version tested here
export UV_CACHE_DIR=$D/.uv UV_PYTHON_INSTALL_DIR=$D/.py UV_LINK_MODE=copy HF_HOME=$D/.hf TORCH_HOME=$D/.torch PYTORCH_ALLOC_CONF=expandable_segments:True PYTHONUNBUFFERED=1
unset PIP_USER
CV=$(nvidia-smi | grep -oE 'CUDA.*Version: [0-9.]+' | grep -oE '[0-9]+\.[0-9]+$'); IDX=cu126; TV=2.13.0
awk "BEGIN{exit !($CV>=13.0)}" && { IDX=cu130; TV=2.14.1; }
echo "== stage: MapAnything setup (CUDA $CV, torch $TV)"
if [ "$(cat .ready 2>/dev/null)" != "$MA" ]; then
  [ "$(df -BG --output=avail . | tail -1 | tr -dc 0-9)" -ge 22 ] || { echo "not enough disk space on the workstation"; exit 1; }
  pip install -q --user uv; export PATH="$(python -m site --user-base)/bin:$PATH"
  [ -d env ] || uv venv -q --python 3.12 --seed env
  . env/bin/activate
  uv pip install -q "torch==$TV" torchvision --index-url "https://download.pytorch.org/whl/$IDX"
  uv pip install -q "git+https://github.com/facebookresearch/map-anything@$MA"
  echo "$MA" > .ready
else . env/bin/activate; fi
echo "== stage: MapAnything"
rm -rf data out results.tgz; tar -xzf data.tgz
python mapanything_depth.py
tar -czf results.tgz -C out .
echo ALL_DONE
