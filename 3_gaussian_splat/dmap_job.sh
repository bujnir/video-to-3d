# DMap on the GPU machine: photos + known camera intrinsics -> a distance map per photo (results.tgz).
# Runs in the same Docker image as train_job.sh, started by run_dense.py; the current folder holds data.tgz.
# Everything it installs stays in this folder (own Python 3.12, PyTorch and model weights, ~6 min the first time).
# LICENCE: DMap's code is Apache-2.0, but the Pi4 weights and DMap's matcher for it are CC BY-NC 4.0: non-commercial only.
set -euo pipefail
DMAP=0892180871eaa7649a23ee60dcfd4cb47fda86af   # pinned: the version tested here
D=$PWD
export UV_CACHE_DIR=$D/.uv UV_PYTHON_INSTALL_DIR=$D/.py DMAP_CACHE_DIR=$D/.kc TRITON_CACHE_DIR=$D/.tc UV_LINK_MODE=copy
unset PIP_USER
CV=$(nvidia-smi | grep -oE 'CUDA.*Version: [0-9.]+' | grep -oE '[0-9]+\.[0-9]+$'); IDX=cu126; TV=2.13.0
awk "BEGIN{exit !($CV>=13.0)}" && { IDX=cu130; TV=2.14.1; }
echo "== stage: DMap setup (CUDA $CV, torch $TV)"
if [ "$(cat .ready 2>/dev/null)" != "$DMAP" ]; then
  pip install -q --user uv; export PATH="$(python -m site --user-base)/bin:$PATH"
  [ -d env ] || uv venv -q --python 3.12 --seed env
  . env/bin/activate
  uv pip install -q "torch==$TV" torchvision --index-url "https://download.pytorch.org/whl/$IDX"
  [ -d dmap ] || git clone -q https://github.com/cvg/dmap
  cd dmap; git cat-file -e "$DMAP" 2>/dev/null || git fetch -q origin; git checkout -q "$DMAP"
  uv pip install -q ./dsolve ".[match,pipeline,pi4]" --extra-index-url "https://download.pytorch.org/whl/$IDX"
  uv pip install -q --no-deps "git+https://github.com/yyfz/Pi4@ee0d1f041b3b7cf5a7164d23722ec03673eb2e67" "git+https://github.com/JeffreyXiang/FlexGEMM@b2fadb29d41846c7981ade6801ffc689fae119cf"
  for w in pi4 dmap_pi4 romaomega; do python -m dmap.matcher.weights fetch $w --dest ../weights; done
  cd ..; echo "$DMAP" > .ready
else . env/bin/activate; fi
echo "== stage: DMap reconstruct"
rm -rf data out results.tgz; tar -xzf data.tgz
export PYTORCH_ALLOC_CONF=expandable_segments:True
dmap reconstruct data/images --model pi4 --out out --weights weights --intrinsics data/sparse/0 --set compute.feature_cache_gib=6
tar -czf results.tgz -C out depth poses.npz metrics.json config.yaml timings.json
echo ALL_DONE
