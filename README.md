# MMGDINO（Code-Only 训练仓库）

这个仓库只提交“代码和脚本”，不提交大模型、数据和训练产物，方便推 GitHub、换机器复现。

## 1. 仓库策略（为什么可以只提代码）

以下目录默认不进 git：

- `resources/`：权重、tokenizer
- `data/`：本地数据与转换产物
- `outputs/`：日志与 checkpoint
- `mmcv/`、`mmdetection/`：外部源码（可在新机器重建）

> 你只需要提交：`scripts/`、`patches/`、`README.md`、`.gitignore` 等代码文件。

## 2. 环境安装（Conda + CUDA 12.6 + PyTorch）

下面是本项目验证通过的一套版本：

- Python: `3.10`
- PyTorch: `2.11.0+cu126`
- TorchVision: `0.26.0+cu126`
- mmengine: `0.10.7`
- mmcv: `2.1.0`
- mmdet: `3.3.0`
- transformers: `5.5.4`

### 2.1 创建 conda 环境

```bash
conda create -n mmgdino python=3.10 -y
conda activate mmgdino
python -m pip install --upgrade pip setuptools wheel
```

### 2.2 安装 PyTorch（CUDA 12.6）

```bash
pip install torch==2.11.0+cu126 torchvision==0.26.0+cu126 \
  --index-url https://download.pytorch.org/whl/cu126
```

验证：

```bash
python -c "import torch; print(torch.__version__, torch.version.cuda, torch.cuda.is_available())"
```

### 2.3 安装 OpenMMLab 及常用依赖

```bash
pip install mmengine==0.10.7 mmcv==2.1.0
pip install numpy scipy opencv-python pycocotools shapely tqdm \
  termcolor rich terminaltables addict yapf transformers
```

## 3. mmcv / mmdetection 如何 clone 与“编译”

### 3.1 我们当前采用的方式（推荐）

- `mmcv`：直接 `pip install mmcv==2.1.0`（含 `mmcv._ext`，无需你手动改 C++ 源码）。
- `mmdetection`：源码 clone + editable 安装（Python 层改动可直接生效）。

如果你想在新机器一键重建 mmdetection 并自动打本地补丁：

```bash
bash scripts/bootstrap_mmdetection.sh
```

该脚本会：

1. clone mmdetection
2. checkout 固定 commit（默认 `44ebd17b`）
3. 应用本仓库补丁 `patches/mmdetection_local.patch`

### 3.2 如需从源码编译 mmcv（可选，不是默认路径）

仅在你 `pip install mmcv` 失败或 `import mmcv._ext` 失败时使用：

```bash
git clone https://github.com/open-mmlab/mmcv.git
cd mmcv
git checkout v2.1.0
MMCV_WITH_OPS=1 FORCE_CUDA=1 pip install -v -e .
```

## 4. 新机器完整落地步骤（从零到可训练）

```bash
git clone <your_repo_url> mmgdino
cd mmgdino

# 1) conda + pytorch + deps
conda create -n mmgdino python=3.10 -y
conda activate mmgdino
python -m pip install --upgrade pip setuptools wheel
pip install torch==2.11.0+cu126 torchvision==0.26.0+cu126 \
  --index-url https://download.pytorch.org/whl/cu126
pip install mmengine==0.10.7 mmcv==2.1.0
pip install numpy scipy opencv-python pycocotools shapely tqdm \
  termcolor rich terminaltables addict yapf transformers

# 2) 重建 mmdetection 并打补丁
bash scripts/bootstrap_mmdetection.sh
```

然后准备本机路径：

- `MMGDINO_CKPT`：`grounding_dino_swin-l_pretrain_all-56d69e78.pth`
- `TEXT_MODEL_NAME`：`bert-base-uncased` 本地目录
- `TRAIN_JSONL` / `VAL_JSONL`：AndroidControl 标注
- `IMG_ROOT`：图片目录

启动训练：

```bash
CUDA_VISIBLE_DEVICES=0,1,2,3 \
MMGDINO_CKPT=/path/to/grounding_dino_swin-l_pretrain_all-56d69e78.pth \
TEXT_MODEL_NAME=/path/to/bert-base-uncased \
TRAIN_JSONL=/path/to/androidcontrol_train.jsonl \
VAL_JSONL=/path/to/androidcontrol_val.jsonl \
IMG_ROOT=/path/to/images \
bash scripts/run_train_mmgdino_androidcontrol.sh
```

## 5. 之前遇到的坑，以及对应解决方案

### 5.1 权重加载失败（PyTorch 2.6+ `weights_only=True` 默认变更）

现象：`Weights only load failed ... HistoryBuffer`

解决：`scripts/train_mmgdino_androidcontrol.py` 已自动把原 checkpoint 转成 `state_dict_only` 再加载。

### 5.2 `transformers` 新版本兼容问题（GroundingDINO 文本分支）

现象包含：

- `BertTokenizer has no attribute batch_encode_plus`
- attention mask 维度/类型问题
- 文本分支 `position_ids` / mask 键错误

解决：已在 `patches/mmdetection_local.patch` 中固化，bootstrap 会自动应用。

### 5.3 数据里坏 span 导致崩溃（`token_positive: [[[0,0]]]`）

现象：`OverflowError: can't convert negative int to unsigned`

解决：`create_positive_map` 已加非法 span 跳过逻辑（已进补丁）。

### 5.4 `HungarianAssigner` 出现 `matrix contains invalid numeric entries`

解决：补丁里对非 finite cost 做了保护性替换（`nan/inf -> 1e8`），避免训练直接中断。

### 5.5 OOM 或显存占用异常

建议：

- 先看 `nvidia-smi`，挑空闲卡再跑
- 降 `BATCH_SIZE`、`NUM_WORKERS`
- 用 `MAX_ITERS=1` 先做冒烟测试

## 6. 补丁维护

本地 mmdetection 改动都在：

- `patches/mmdetection_local.patch`

如果你后续改了 `mmdetection/`，重新导出补丁：

```bash
git -C mmdetection diff > patches/mmdetection_local.patch
```
