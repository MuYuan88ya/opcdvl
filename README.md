# OPCDVL

`OPCDVL` 是在原版 `OPCD` 主线上做的最小多模态实验分支。目标不是重写 trainer，而是直接在已经改过的 `consolidate` 主流程里补齐三件事：

- 多模态数据接入
- privileged prompt 重建
- 多模态 reward / validation 闭环

原版 `OPCD` 作为子模块保存在 `./opcd`。如果你想查看原始说明或逐文件对照，请直接参考：

- 原版代码：`./opcd`
- 原版说明：`./opcd/README.md`

## 当前实验语义

默认模式是 `crop`：

- student 在原图上 rollout
- privileged 分支把同一条 prompt 里的图像 payload 换成 crop 图
- privileged 分支只对同一条 sampled response 打分
- actor 目标仍然是 reverse KL

兼容模式是 `system_prompt`：

- student 路径保持不变
- privileged 分支只在 `raw_prompt` 前面插入 system message
- 图像保持不变

这两个模式共用同一条训练主线，不新增平行 trainer。

## 科研命题

这个分支当前想验证的不是“crop 图单独回答得更好”这么简单，而是下面这个更具体的科研命题：

- 在高分辨率多模态场景里，MLLM 可能会被大量图像 token 里的无关噪音干扰
- 原图里明明包含答案线索，但模型仍然回答错误
- 如果给同一道题对应的目标区域 crop，模型在 privileged 视角下可以回答正确
- 那么可以把这个 crop 视为视觉版的 privileged information，对应到原始 `OPCD` 里需要蒸馏的 `system prompt`
- 我们希望沿用 `OPCD` 的 consolidate / self-distillation 主线，让 student 继续在原图上 rollout，同时让 privileged 分支只在同一条 sampled response 上使用 crop 信息打分，从而推动模型学到更好的隐式注意力对齐

换句话说，这个仓库的核心问题不是做一个“crop teacher 单独推理”的新系统，而是检验：

- **`OPCD` 这条 privileged-learning 主线，能否被正确迁移到多模态 crop 特权信息场景**
- **这种迁移是否足以支持第一轮实验**

## 仓库结构

- `./opcd`
  原版 `OPCD` 子模块，只读参考基线。
- `./verl/verl/utils/dataset/rl_dataset.py`
  当前主流程的数据集实现。这里负责保留多模态 `raw_prompt`，并在 `re_tokenize(...)` 时重建 `multi_modal_inputs`。
- `./verl/verl/trainer/ppo/ray_trainer.py`
  consolidate 主线。这里负责在 privileged 分支重建 crop / system prompt。
- `./verl/verl/utils/opcdvl_multimodal.py`
  crop prompt rebuild、system prompt rebuild、默认 VQA reward parser。
- `./tools/opcdvl_dataset_tools.py`
  数据校验工具。训练前单独跑，和训练过程解耦。
- `./scripts/mm_consolidate.sh`
  当前推荐的多模态训练入口。
- `./AGENTS.md`
  给后续会话看的项目约定、核心流程和代码地图。

## 数据准备

数据准备和训练是解耦的。

训练脚本不会负责生成 parquet，也不会隐式改写数据。它只消费已经准备好的 dataset root。当前默认数据目录是：

- `./data/muyuho/opcdmini`

这个目录的最小结构应该是：

```text
dataset_root/
  prepared/
    train.parquet
    val.parquet
  images/
    original_images/
    crop/
```

当前推荐的数据准备方式只有一条：直接从 Hugging Face 下载 `muyuho/opcdmini` 到当前仓库的数据目录。

```bash
uv run --no-project --with huggingface_hub python ./tools/opcdvl_dataset_tools.py download \
  --output-dir ./data/muyuho/opcdmini \
  --repo-id muyuho/opcdmini
```

这个命令会自动完成三件事：

- 下载 `prepared/*.parquet`
- 下载并解压 `original_images.tar.gz` / `crop_images.tar.gz`
- 解压完成后删除压缩包

`train.parquet` / `val.parquet` 当前推荐字段如下。

默认 `crop` 契约：

- `problem`
  包含 `<image>` 占位符的 prompt。
- `original_images`
  student 路径看到的图像列表。
- `crop_images`
  privileged 路径替换进去的 crop 图像列表。
- `reward_model.ground_truth`
  默认 reward 使用的标准答案。
- `extra_info`
  可选附加信息。

兼容 `system_prompt` 的单路多模态契约：

- `problem`
- `original_images`，或者你通过 `--image_key` 指定的其他图像字段
- `reward_model.ground_truth`

注意：

- parquet 里的图像路径推荐保持相对路径，例如 `images/original_images/...`
- `RLHFDataset` 现在会自动按 parquet 所在 dataset root 解析这些相对路径
- 这意味着当前仓库可以直接读取 `./data/.../prepared/*.parquet`，不需要先把图像路径改成绝对路径
- 数据 payload 默认不提交到 Git，`./data` 目录主要作为本地实验数据根目录使用
- 本仓库不再提供“从其他本地目录复制数据”的入口，只保留 Hugging Face 下载路径

## 数据校验

训练前建议先单独校验 prepared dataset：

```bash
uv run --no-project --with pandas --with pyarrow python ./tools/opcdvl_dataset_tools.py validate \
  --data-dir ./data/muyuho/opcdmini \
  --prompt-key problem \
  --image-key original_images \
  --crop-image-key crop_images \
  --privileged-mode crop
```

这个校验会检查：

- 必需列是否存在
- prompt 是否包含 `<image>`
- student / crop 图像路径是否能相对 dataset root 正确解析
- `reward_model.ground_truth` 是否存在
- train / val 是否在 student 图像上发生泄漏

## 训练

推荐直接从仓库根目录运行：

```bash
bash ./scripts/mm_consolidate.sh \
  --model Qwen/Qwen2.5-VL-3B-Instruct \
  --exp_name opcdvl-crop \
  --data_dir ./data/muyuho/opcdmini
```

这个脚本会做三件事：

1. 从 `data_dir/prepared/train.parquet` 和 `data_dir/prepared/val.parquet` 发现数据
2. 在训练前调用 `./tools/opcdvl_dataset_tools.py validate`
3. 启动 `python -m verl.trainer.main_ppo`

它不会自动下载数据。数据下载、解压和压缩包清理由 `./tools/opcdvl_dataset_tools.py download` 单独负责。

如果你已经有明确的 parquet 文件，也可以绕过 `data_dir`，直接传：

```bash
bash ./scripts/mm_consolidate.sh \
  --model Qwen/Qwen2.5-VL-3B-Instruct \
  --exp_name opcdvl-crop \
  --train_files ./data/muyuho/opcdmini/prepared/train.parquet \
  --val_files ./data/muyuho/opcdmini/prepared/val.parquet
```

跑 `system_prompt` 兼容模式：

```bash
bash ./scripts/mm_consolidate.sh \
  --model Qwen/Qwen2.5-VL-3B-Instruct \
  --exp_name opcdvl-system \
  --data_dir ./data/muyuho/opcdmini \
  --privileged_mode system_prompt \
  --image_key original_images \
  --exp_path ./system_prompts/teacher.txt
```

最常用参数：

- `--data_dir`
  dataset root。脚本默认使用 `./data/muyuho/opcdmini`。
- `--prompt_key`
  默认为 `problem`。
- `--image_key`
  默认为 `original_images`。
- `--crop_image_key`
  默认为 `crop_images`。
- `--privileged_mode`
  `crop` 或 `system_prompt`。
- `--exp_path`
  仅 `system_prompt` 模式需要。
- `--skip_validate_dataset`
  跳过训练前数据校验。

## 代码上的关键差异

相对 `./opcd`，当前实验真正保留的主差异主要集中在这些文件：

- `./verl/verl/utils/dataset/rl_dataset.py`
- `./verl/verl/trainer/ppo/ray_trainer.py`
- `./verl/verl/trainer/ppo/reward.py`
- `./verl/verl/trainer/config/ppo_trainer.yaml`
- `./verl/verl/utils/opcdvl_multimodal.py`
- `./scripts/mm_consolidate.sh`
- `./tools/opcdvl_dataset_tools.py`

它们分别负责：

- 数据集读取相对图像路径，并在 `re_tokenize(...)` 时保留多模态信息
- consolidate 主线里重建 privileged prompt
- 默认多模态 reward
- 多模态实验相关开关
- crop / system prompt helper
- 数据入口和训练启动
- 数据校验

## 设计约束

当前仓库默认遵守这些约束：

- 优先适配框架，不重构框架
- 优先在脚本、helper、配置和数据重建逻辑里解决问题
- 只有必要时才改 trainer 主线，而且要保持 consolidate 语义不变
- 不修改 `./opcd` 子模块
- 文档示例统一使用相对路径

如果你要继续扩这个实验，建议先读：

1. `./AGENTS.md`
2. `./scripts/mm_consolidate.sh`
3. `./tools/opcdvl_dataset_tools.py`
4. `./verl/verl/utils/dataset/rl_dataset.py`
5. `./verl/verl/trainer/ppo/ray_trainer.py`
