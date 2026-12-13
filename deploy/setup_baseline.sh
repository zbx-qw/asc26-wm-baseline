#!/bin/bash
# ASC26 Problem 3 (UnifoLM-WMA-0) Baseline Environment Setup
# Reproduces the environment on this server (Ubuntu 24.04, NVIDIA CUDA 12.x).
# Mirrors used: TUNA (conda/PyPI), gh-proxy (GitHub archives), ModelScope (HF-like weights).
#
# NOTE: This script installs user-level software only. No sudo required.
set -euo pipefail

ROOT=/mnt/data/zj/asc26
PROJECT=$ROOT/unifolm-world-model-action
CONDA=$ROOT/miniconda3
ENV=asc26-worldmodel
REC=$ROOT/deploy-records
HF_HOME_DIR=$ROOT/hf_cache
ASC_REPO=$ROOT/asc26-repo
DATA_ROOT=$PROJECT/examples/world_model_interaction_prompts

CONDA_FORGE=https://mirrors.tuna.tsinghua.edu.cn/anaconda/cloud/conda-forge
PYPI=https://pypi.tuna.tsinghua.edu.cn/simple
GH_PROXY=https://gh-proxy.com

mkdir -p "$ROOT" "$REC" "$HF_HOME_DIR"

# ---------------------------------------------------------------- 1. Miniconda
if [ ! -x "$CONDA/bin/conda" ]; then
    curl -L --retry 3 -o "$ROOT/Miniconda3-py310.sh" \
        "https://mirrors.tuna.tsinghua.edu.cn/anaconda/miniconda/Miniconda3-py310_25.1.1-2-Linux-x86_64.sh"
    bash "$ROOT/Miniconda3-py310.sh" -b -p "$CONDA"
fi
"$CONDA/bin/conda" init bash
"$CONDA/bin/conda" config --set auto_activate_base false

# ------------------------------------------------------- 2. Conda environment
if ! "$CONDA/bin/conda" env list | grep -q "^$ENV "; then
    "$CONDA/bin/conda" create -y -n "$ENV" --override-channels -c "$CONDA_FORGE" \
        python=3.10.18 pinocchio=3.2.0 ffmpeg=7.1.1
fi
PY="$CONDA/envs/$ENV/bin/python"
PIP="$CONDA/envs/$ENV/bin/pip"

# ------------------------------------------- 3. HuggingFace mirror (runtime)
mkdir -p "$CONDA/envs/$ENV/etc/conda/activate.d" "$CONDA/envs/$ENV/etc/conda/deactivate.d"
cat > "$CONDA/envs/$ENV/etc/conda/activate.d/asc26_env.sh" <<'SH'
export HF_ENDPOINT=https://hf-mirror.com
export HF_HOME=/mnt/data/zj/asc26/hf_cache
# nvidia-smi / PCI bus order: device 0 is the A100-40GB, which the model needs
export CUDA_DEVICE_ORDER=PCI_BUS_ID
SH
cat > "$CONDA/envs/$ENV/etc/conda/deactivate.d/asc26_env.sh" <<'SH'
unset HF_ENDPOINT
unset HF_HOME
unset CUDA_DEVICE_ORDER
SH

# ------------------------------------------------------------ 4. PyTorch
$PIP install torch==2.3.1 torchvision==0.18.1 --no-cache-dir -i "$PYPI"

# ------------------------------------- 5. Project source (archive, no git history)
if [ ! -d "$PROJECT" ]; then
    cd "$ROOT"
    curl -L --retry 3 -o unifolm-main.tar.gz \
        "$GH_PROXY/https://github.com/unitreerobotics/unifolm-world-model-action/archive/refs/heads/main.tar.gz"
    mkdir -p "$PROJECT"
    tar -xzf unifolm-main.tar.gz -C "$PROJECT" --strip-components=1
fi

# -------------------------------------------- 6. dlimp submodule (pinned commit)
DLIMP_REV=5edaa4691567873d495633f2708982b42edf1972
if [ ! -f "$PROJECT/external/dlimp/setup.py" ]; then
    cd "$ROOT"
    curl -L --retry 3 -o dlimp-pinned.tar.gz \
        "$GH_PROXY/https://github.com/kvablack/dlimp/archive/$DLIMP_REV.tar.gz"
    rm -rf "$PROJECT/external/dlimp"
    mkdir -p "$PROJECT/external/dlimp"
    tar -xzf dlimp-pinned.tar.gz -C "$PROJECT/external/dlimp" --strip-components=1
fi

# -------------------------------------------------- 7. Python dependencies
cat > "$REC/constraints.txt" <<'C'
numpy==1.24.2
protobuf==3.20.3
tensorflow==2.15.0
tensorflow-addons==0.23.0
keras==2.15.0
C
# TensorFlow must be pre-installed so pip does not backtrack over TF 2.16+
$PIP install tensorflow==2.15.0 --no-cache-dir -i "$PYPI"
cd "$PROJECT"
$PIP install -e . --no-cache-dir -c "$REC/constraints.txt" -i "$PYPI"
$PIP install -e external/dlimp --no-cache-dir -c "$REC/constraints.txt" -i "$PYPI"

# ---------------------------------------------------- 8. Model checkpoint (16.7 GB)
mkdir -p "$PROJECT/ckpts"
CKPT="$PROJECT/ckpts/unifolm_wma_dual.ckpt"
if [ ! -f "$CKPT" ]; then
    curl -L -C - --retry 20 --retry-delay 5 --connect-timeout 30 \
        -o "$CKPT.part" \
        "https://modelscope.cn/models/unitreerobotics/UnifoLM-WMA-0-Dual/resolve/master/unifolm_wma_dual.ckpt"
    mv "$CKPT.part" "$CKPT"
fi
echo "f5c5202b41bbda777e2a861104a8886e9c2b0cd981d496a8bffaa67e0149c7ef  $CKPT" | sha256sum -c -

# -------------------------------------------------------- 9. ASC test data
if [ ! -f "$ASC_REPO/psnr_score_for_challenge.py" ]; then
    cd "$ROOT"
    curl -L --retry 3 -o asc26-data.tar.gz \
        "$GH_PROXY/https://github.com/ASC-Competition/ASC26-Embodied-World-Model-Optimization/archive/refs/heads/main.tar.gz"
    mkdir -p "$ASC_REPO"
    tar -xzf asc26-data.tar.gz -C "$ASC_REPO" --strip-components=1
fi
for d in unitree_g1_pack_camera unitree_z1_dual_arm_cleanup_pencils \
         unitree_z1_dual_arm_stackbox unitree_z1_dual_arm_stackbox_v2 unitree_z1_stackbox; do
    rm -rf "$PROJECT/$d"
    cp -a "$ASC_REPO/$d" "$PROJECT/$d"
done
cp -a "$ASC_REPO/psnr_score_for_challenge.py" "$PROJECT/"

# ------------------------------------- 10. Normalization-stats root for YAML
# data.setup() instantiates all five datasets and reads:
#   <data_dir>/<dataset>.csv and <data_dir>/transitions/<dataset>/meta_data/stats.safetensors
for d in unitree_g1_pack_camera unitree_z1_dual_arm_cleanup_pencils \
         unitree_z1_dual_arm_stackbox unitree_z1_dual_arm_stackbox_v2 unitree_z1_stackbox; do
    for file in "$DATA_ROOT/$d.csv" "$DATA_ROOT/transitions/$d/meta_data/stats.safetensors"; do
        [[ -s "$file" ]] || { echo "Missing upstream data: $file" >&2; exit 1; }
    done
done

# ------------------------------------------- 11. Configure data_dir (only change)
config="$PROJECT/configs/inference/world_model_interaction.yaml"
sed -i -e "s#^        data_dir: '/path/to/unifolm-world-model-action/examples/world_model_interaction_prompts'#        data_dir: '$DATA_ROOT'#" \
       -e "s#^        data_dir: '$ROOT/wm_data_root'#        data_dir: '$DATA_ROOT'#" "$config"
tr -d '\r' < "$config" | grep -Fx "        data_dir: '$DATA_ROOT'" >/dev/null || {
    echo "Unexpected data_dir in $config" >&2
    exit 1
}

# ------------------------------------- 12. OpenCLIP ViT-H-14 cache (runtime dep)
CLIP_SHA=9a78ef8e8c73fd0df621682e7a8e8eb36c6916cb3c16b291a082ecd52ab79cc4
CLIP_REV=2ab0b55fe588aabc64118728b097ac26a18f9f60
CLIP_DIR=$HF_HOME_DIR/hub/models--laion--CLIP-ViT-H-14-laion2B-s32B-b79K
if [ ! -f "$CLIP_DIR/blobs/$CLIP_SHA" ]; then
    mkdir -p "$HF_HOME_DIR/downloads"
    curl -L -C - --retry 20 --retry-delay 5 \
        -o "$HF_HOME_DIR/downloads/open_clip_pytorch_model.bin" \
        "https://modelscope.cn/models/laion/CLIP-ViT-H-14-laion2B-s32B-b79K/resolve/master/open_clip_pytorch_model.bin"
    echo "$CLIP_SHA  $HF_HOME_DIR/downloads/open_clip_pytorch_model.bin" | sha256sum -c -
    mkdir -p "$CLIP_DIR/blobs" "$CLIP_DIR/snapshots/$CLIP_REV" "$CLIP_DIR/refs"
    mv "$HF_HOME_DIR/downloads/open_clip_pytorch_model.bin" "$CLIP_DIR/blobs/$CLIP_SHA"
    ln -sfn "../../blobs/$CLIP_SHA" "$CLIP_DIR/snapshots/$CLIP_REV/open_clip_pytorch_model.bin"
    echo "$CLIP_REV" > "$CLIP_DIR/refs/main"
fi

# -------------------------------------------- 13. Optional: baseline git snapshot
if [ ! -d "$PROJECT/.git" ]; then
    cd "$PROJECT"
    git init -q
    printf '/ckpts/\n/unitree_g1_pack_camera/\n/unitree_z1_dual_arm_cleanup_pencils/\n/unitree_z1_dual_arm_stackbox/\n/unitree_z1_dual_arm_stackbox_v2/\n/unitree_z1_stackbox/\n*.part\n' >> .git/info/exclude
    git add -A
    git -c user.name=zj -c user.email=zj@local commit -q -m "Pristine upstream snapshot"
fi

echo "Setup complete."
echo "Project : $PROJECT"
echo "Env     : $ENV"
echo "Activate: source $CONDA/etc/profile.d/conda.sh && conda activate $ENV"
