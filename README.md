# pi05-final 评测整理

本目录整理了 `libero_spatial` 评测所需的核心代码与脚本，用于按“服务端 policy + 客户端评测”方式运行。

## 目录结构
- `src/openpi/`：核心模型与服务逻辑
- `packages/openpi-client/`：客户端依赖包
- `checkpoints/pi05_libero_pytorch/`：模型权重
- `scripts/serve_policy.py`：服务端启动脚本
- `examples/libero/main.py`：客户端评测脚本

## 服务端启动（pi0 环境）
> 下面命令包含：QVLA W8A16、AutoPrune剪枝、SmoothCache。

## pi0 环境安装（按 openpi 官方）
以下命令在 **pi0 环境** 中执行（来自 openpi 官方 README）：
```
git clone --recurse-submodules git@github.com:Physical-Intelligence/openpi.git
cd openpi
GIT_LFS_SKIP_SMUDGE=1 uv sync
GIT_LFS_SKIP_SMUDGE=1 uv pip install -e .
```
如需启用 `transformers_replace` 补丁（pi0 环境）：
```
cp -r ./src/openpi/models_pytorch/transformers_replace/* \
  path/conda_env/pi0/lib/python3.11/site-packages/transformers/ # path=你的工作区根目录
```

## pi05_libero 模型下载（openpi 官方）
以下命令在 openpi 仓库中执行：
```
python - <<'PY'
from openpi.shared import download
print(download.maybe_download("gs://openpi-assets/checkpoints/pi05_libero"))
PY
```

## pi05_libero 转 PyTorch（openpi 官方）
以下命令在 openpi 仓库中执行：
```
uv run examples/convert_jax_model_to_pytorch.py \
  --checkpoint_dir gs://openpi-assets/checkpoints/pi05_libero \
  --config_name pi05_libero \
  --output_path path/final/pi05-final/checkpoints/pi05_libero_pytorch # path=你的工作区根目录
```

## 环境同步（pi0）
按照 openpi 官方指导下载环境 pi0。
当 `transformers_replace` 有自定义修改时，需要先覆盖到 `pi0` 环境的 `transformers` 包：
```
cp -r path/final/pi05-final/src/openpi/models_pytorch/transformers_replace/models/* \
  path/conda_env/pi0/lib/python3.11/site-packages/transformers/models/
```
完成后重启服务端生效。

```
cd path/final/pi05-final # path=你的工作区根目录
source path/miniconda3/etc/profile.d/conda.sh # path=你的工作区根目录
conda activate path/conda_env/pi0 # path=你的工作区根目录
export PYTHONPATH=path/final/pi05-final/src:path/final/pi05-final/packages/openpi-client/src # path=你的工作区根目录
CUDA_VISIBLE_DEVICES=4 TORCHDYNAMO_DISABLE=1 \
python path/final/pi05-final/scripts/serve_policy.py \
  --smoothcache-schedule "path/SmoothCache/smoothcache_schedules/diffuser_schedule.json" \ # path=你的工作区根目录
  --smoothcache-verbose \
  --pytorch-llm-w8a16 \
  --disable-kv-cache \
  --autoprune-enable \
  --autoprune-target-token-num 256 \
  --autoprune-single-view-index 0 \
  policy:checkpoint \
  --policy.config pi05_libero \
  --policy.dir "path/final/pi05-final/checkpoints/pi05_libero_pytorch" # path=你的工作区根目录
```


## 客户端评测（libero 环境）
按照 libero 官方指导下载环境 libero。
```
cd path/final/pi05-final # path=你的工作区根目录
source path/miniconda3/etc/profile.d/conda.sh # path=你的工作区根目录
conda activate path/conda_env/libero # path=你的工作区根目录
export PYTHONPATH=path/final/pi05-final/packages/openpi-client/src # path=你的工作区根目录
python path/final/pi05-final/examples/libero/main.py \
  --args.task-suite-name libero_spatial \
  --args.host 0.0.0.0 \
  --args.port 8000
```

## libero 环境安装（按 LIBERO 官方）
以下命令在 **libero 环境** 中执行（来自 LIBERO 官方 README）：
```
conda create -n libero python=3.8.13
conda activate libero
git clone https://github.com/Lifelong-Robot-Learning/LIBERO.git
cd LIBERO
pip install -r requirements.txt
pip install torch==1.11.0+cu113 torchvision==0.12.0+cu113 torchaudio==0.11.0 --extra-index-url https://download.pytorch.org/whl/cu113
pip install -e .
```

## libero-spatial 数据集下载（按 LIBERO 官方）
以下命令在 LIBERO 仓库中执行：
```
python benchmark_scripts/download_libero_datasets.py --datasets libero_spatial
```

## 说明
- 服务端必须先启动，客户端再评测。
- `--autoprune-*` / `--smoothcache-*` 需放在 `policy:checkpoint` **之前**。
- 如遇 `1011 internal error`，通常是服务端模型前向异常，需查看服务端日志定位。
