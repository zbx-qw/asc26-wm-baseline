#!/bin/bash
set +e
source /mnt/data/zj/asc26/miniconda3/etc/profile.d/conda.sh
conda activate asc26-worldmodel
P=/mnt/data/zj/asc26/unifolm-world-model-action
echo "===== $(date -u) SYSTEM ====="
uname -a
head -2 /etc/os-release
echo "===== CPU/MEM ====="
lscpu | grep -E "Model name|Socket|Core\(s\) per socket|CPU\(s\):" | head -5
free -h | head -2
echo "===== GPU ====="
nvidia-smi --query-gpu=index,name,memory.total,driver_version --format=csv,noheader
echo "===== PYTHON ENV ====="
echo "CONDA_DEFAULT_ENV=$CONDA_DEFAULT_ENV"
which python3
python3 -V
echo "CUDA_DEVICE_ORDER=$CUDA_DEVICE_ORDER"
echo "HF_HOME=$HF_HOME"
echo "===== TORCH ====="
python3 - <<'PY'
import torch, torchvision, xformers
print("torch", torch.__version__, "torchvision", torchvision.__version__, "xformers", xformers.__version__)
print("cuda available", torch.cuda.is_available(), "runtime", torch.version.cuda)
print("device0", torch.cuda.get_device_name(0))
x = torch.randn(1024, 1024, device='cuda')
y = x @ x
print("gpu matmul finite:", bool(torch.isfinite(y).all()))
import xformers.ops as xops
q = torch.randn(2, 64, 8, 64, device='cuda', dtype=torch.float16)
print("xformers attention ok:", tuple(xops.memory_efficient_attention(q, q, q).shape))
PY
echo "===== IMPORTS ====="
python3 - <<'PY'
import importlib
for m in ['transformers','diffusers','accelerate','decord','cv2','moviepy','pinocchio',
          'tensorflow','dlimp','unifolm_wma','open_clip','pytorch_lightning',
          'fairscale','safetensors','h5py']:
    try:
        mod = importlib.import_module(m)
        print("OK  ", m, getattr(mod, '__version__', ''))
    except Exception as e:
        print("FAIL", m, type(e).__name__, e)
PY
echo "===== PIP CHECK ====="
pip check
echo "===== FFMPEG ====="
ffmpeg -version | head -1
echo "===== CHECKPOINT ====="
ls -l "$P/ckpts/unifolm_wma_dual.ckpt"
sha256sum "$P/ckpts/unifolm_wma_dual.ckpt"
echo "===== OPENCLIP CACHE ====="
python3 -c "import os; print(os.path.realpath(os.path.join(os.environ['HF_HOME'], 'hub/models--laion--CLIP-ViT-H-14-laion2B-s32B-b79K/snapshots/1c2b8495b28150b8a4922ee1c8edee224c284c0c/open_clip_pytorch_model.bin')))"
echo "===== DATA CONFIG ====="
python3 - <<'PY' || exit 1
from pathlib import Path
from omegaconf import OmegaConf
project = Path('/mnt/data/zj/asc26/unifolm-world-model-action')
config = OmegaConf.load(project / 'configs/inference/world_model_interaction.yaml')
root = Path(config.data.params.test.params.data_dir)
expected = project / 'examples/world_model_interaction_prompts'
if root != expected:
    raise SystemExit(f'Incorrect data_dir: {root}, expected {expected}')
print('data_dir:', root)
PY
echo "===== 20 CASES COMPLETENESS ====="
python3 - <<'PY'
import os, glob
P = '/mnt/data/zj/asc26/unifolm-world-model-action'
ds = ['unitree_g1_pack_camera','unitree_z1_dual_arm_cleanup_pencils',
      'unitree_z1_dual_arm_stackbox','unitree_z1_dual_arm_stackbox_v2',
      'unitree_z1_stackbox']
n = 0
bad = []
for d in ds:
    for c in range(1, 5):
        base = f'{P}/{d}/case{c}'
        pd = f'{base}/world_model_interaction_prompts'
        need = [f'{base}/run_world_model_interaction.sh',
                f'{base}/{d}_case{c}.mp4',
                f'{pd}/{d}.csv',
                f'{pd}/transitions/{d}/meta_data/stats.safetensors']
        imgs = glob.glob(f'{pd}/images/{d}/*.png')
        h5 = glob.glob(f'{pd}/transitions/{d}/*.h5')
        if all(os.path.exists(x) for x in need) and imgs and h5:
            n += 1
        else:
            bad.append((d, c))
print(f'complete cases: {n}/20; bad: {bad}')
PY
echo "===== RUN SCRIPTS SYNTAX ====="
cd "$P"
for f in unitree_*/case*/run_world_model_interaction.sh; do
    bash -n "$f" || echo "SYNTAX FAIL $f"
done
echo "bash -n OK for 20 scripts"
echo "===== YAML DIFF ====="
git diff -- configs/inference/world_model_interaction.yaml
echo "===== DISK ====="
df -h /mnt/data / | tail -2
echo "===== GIT STATUS ====="
git status --short
