# OPCDVL

`OPCDVL` 是基于原版 `OPCD` 做的最小多模态实验分支，目标不是重写训练框架，而是在原有 `consolidate` 主线里补齐视觉数据接入、特权分支重建、以及多模态 reward/validation 的闭环。

原版代码作为子模块保存在 `./opcd`。如果你想看原始说明、原始脚本或和上游逐文件对照，请直接参考：

- [原版 README](./opcd/README.md)
- 原版子模块目录：`./opcd`

## 当前实验目标

当前仓库聚焦一个实验方向：

- 默认实验模式是 `crop`
- 保留 `system_prompt` 兼容模式
- 不新增平行 trainer
- 直接复用原本已经改过的 `OPCD` consolidate 主流程
- 只在必要位置补多模态支持

训练语义保持不变：

- student 分支负责 rollout
- privileged 分支只对同一条 response 打分
- 不做 privileged-side rollout
- actor 仍然走 reverse KL

## 仓库关系

- `./opcd`：原版 `OPCD`，作为只读参考基线
- 当前根目录：当前实验分支，保留可运行代码

建议把当前仓库理解为：

1. `./opcd` 提供原版参照
2. 当前根目录只保留必要的实验改动
3. 后续所有修改都应先和 `./opcd` 对比，再决定是否真的需要动主线

## 关键代码差异

当前相对原版真正需要关注的文件主要只有这些：

- `./verl/verl/utils/dataset/rl_dataset.py`
- `./verl/verl/trainer/ppo/ray_trainer.py`
- `./verl/verl/trainer/ppo/reward.py`
- `./verl/verl/trainer/config/ppo_trainer.yaml`
- `./verl/verl/utils/opcdvl_multimodal.py`
- `./scripts/mm_consolidate.sh`
- `./AGENTS.md`
- `./README.md`

其中职责如下：

- `./verl/verl/utils/dataset/rl_dataset.py`
  - 让 `raw_prompt` 保留真实图像 payload
  - 让 `re_tokenize(...)` 在有 `processor` 时重新生成 `multi_modal_inputs`
- `./verl/verl/trainer/ppo/ray_trainer.py`
  - 在 consolidate 主线里重建 privileged prompt
  - 支持 `crop` 与 `system_prompt` 两种特权模式
  - 复用同一条 sampled response
- `./verl/verl/trainer/ppo/reward.py`
  - 多模态模式下默认走 VQA 风格 reward
- `./verl/verl/trainer/config/ppo_trainer.yaml`
  - 增加多模态实验开关
- `./verl/verl/utils/opcdvl_multimodal.py`
  - 收纳 crop / system prompt 重建与默认答案解析 helper
- `./scripts/mm_consolidate.sh`
  - 当前多模态实验入口脚本

## 当前支持的数据契约

默认 `crop` 契约：

- `prompt` 中包含 `<image>`
- student 图像字段来自 `data.image_key`，默认可设为 `original_images`
- privileged 图像字段来自 `trainer.crop_image_key`，默认是 `crop_images`
- `reward_model.ground_truth` 存在

兼容 `system_prompt` 的单路多模态契约：

- `prompt` 中包含 `<image>`
- 只提供一个图像字段，例如 `images`
- `reward_model.ground_truth` 存在

## 快速使用

先初始化原版子模块：

```bash
git submodule update --init --recursive
```

多模态 consolidate 入口：

```bash
bash ./scripts/mm_consolidate.sh \
  --model Qwen/Qwen2.5-VL-3B-Instruct \
  --exp_name opcdvl-crop-exp \
  --train_files ./data/train.parquet \
  --val_files ./data/val.parquet \
  --prompt_key prompt \
  --image_key original_images \
  --crop_image_key crop_images \
  --privileged_mode crop
```

如果要跑 `system_prompt` 兼容模式：

```bash
bash ./scripts/mm_consolidate.sh \
  --model Qwen/Qwen2.5-VL-3B-Instruct \
  --exp_name opcdvl-sys-exp \
  --train_files ./data/train.parquet \
  --val_files ./data/val.parquet \
  --prompt_key prompt \
  --image_key images \
  --privileged_mode system_prompt \
  --exp_path ./system_prompts/medmcqa.txt
```

## 设计原则

- 先适配实验，再动框架
- 优先在 helper、config、脚本、局部 trainer hook 上改
- 如果必须改主线，只做语义保持的最小补丁
- 文档和说明统一使用相对路径
- 对照原版时，以 `./opcd` 为准
