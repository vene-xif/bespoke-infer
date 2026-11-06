#!/bin/bash
# Owner-run setup (see docs/STATUS.md): exllamav3 master built for sm_86 on vene, as an OFFLINE measuring tool for
# M0-PLAN O3 (per-layer parity dumps on the pinned quant). Not a dependency of Bespoke; its code is never copied.
set -e
T=/mnt/chonker/bespoke-data/tools
mkdir -p "$T" && cd "$T"
[ -d exllamav3 ] || git clone -q https://github.com/turboderp-org/exllamav3.git
cd exllamav3 && git log -1 --format='exllamav3 commit %H %cd'
[ -d "$T/venv-exl3" ] || python3 -m venv --system-site-packages "$T/venv-exl3"
. "$T/venv-exl3/bin/activate"
python -c "import torch; print('torch', torch.__version__)"
export TORCH_CUDA_ARCH_LIST=8.6 MAX_JOBS=10 CUDA_HOME=/usr/local/cuda-13.2
pip install -q -e . 2>&1 | tail -20
python -c "import exllamav3, exllamav3.architecture.qwen4_exp; print('exllamav3 ok', exllamav3.__file__)"
echo SETUP_DONE
