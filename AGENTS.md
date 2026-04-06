# OPCDVL Session Guide

## 项目定位

`OPCDVL` 是基于 `./opcd` 的最小多模态实验分支。

- `./opcd` 是原版基线，只读参考
- 当前根目录是实验分支
- 目标是验证原有 `OPCD` consolidate 主线能否直接承载多模态特权训练

这个仓库的默认工作方式不是“新写一套 trainer”，而是“在已有主线里补齐多模态实验需要的最小差异”。

## 默认实验设定

默认 privileged mode 是 `crop`。

实验语义固定为：

- student 看原图
- privileged 分支看 crop 图
- 两个分支共享同一条 student rollout 出来的 response
- privileged 分支只打分，不单独 rollout
- actor 目标仍然是 reverse KL

兼容模式是 `system_prompt`：

- student 路径不变
- privileged 分支只在 `raw_prompt` 前插 system message
- 图像保持不变

## 数据准备原则

数据准备和训练过程必须解耦。

当前推荐直接使用：

- `./data/muyuho/opcdmini`

训练脚本只消费 prepared dataset root，不负责生成 parquet。推荐数据结构：

```text
dataset_root/
  prepared/
    train.parquet
    val.parquet
  images/
    original_images/
    crop/
```

如果数据目录里只有：

- `prepared/train.parquet`
- `prepared/val.parquet`
- `original_images.tar.gz`
- `crop_images.tar.gz`

那么先执行：

- `python ./tools/opcdvl_dataset_tools.py materialize --data-dir ./data/muyuho/opcdmini`

如果手头已经有 sibling 仓库里的现成数据，可以先镜像到当前仓库：

- `python ./tools/opcdvl_dataset_tools.py mirror --source-dir ../opcdimage/data/muyuho/opcdmini --output-dir ./data/muyuho/opcdmini`

默认字段契约：

- `problem`
- `original_images`
- `crop_images`
- `reward_model.ground_truth`
- 可选 `extra_info`

重要约定：

- parquet 里图像路径优先保持相对路径
- 当前 `RLHFDataset` 会按 dataset root 自动解析这些相对路径
- 训练前优先用 `./tools/opcdvl_dataset_tools.py validate` 校验数据，而不是把检查塞进 trainer 逻辑
- 图像归档解压也属于独立的数据准备步骤，不要塞进训练主线
- repo 里的 `./data` 是当前实验的本地数据根目录，不再默认依赖 `../opcdimage/data`

## 核心方法流程

当前主线的核心流程可以按下面理解：

1. `RLHFDataset` 从 prepared parquet 读取样本，并把相对图像路径解析到 dataset root
2. `RLHFDataset.__getitem__` 构建带真实图像 payload 的 `raw_prompt`
3. student 分支在原图条件下 rollout
4. consolidate 阶段从 `raw_prompt` 重建 privileged prompt
5. `crop` 模式只替换图像 payload
6. `system_prompt` 模式只插入 system message
7. privileged 分支对同一条 response 重新 tokenization 并打分
8. actor 继续使用 reverse KL 做更新

判断一个改动是否合理时，先检查它会不会破坏上面这 8 步中的任何一步。

## 最重要的代码位置

- `./scripts/mm_consolidate.sh`
  当前推荐训练入口。负责发现 prepared dataset、调用数据校验、再启动 `main_ppo`。
- `./tools/opcdvl_dataset_tools.py`
  数据校验工具。这里应该放数据入口检查，而不是把数据准备耦合进 trainer。
- `./verl/verl/utils/dataset/rl_dataset.py`
  多模态数据读取主入口。这里负责相对图像路径解析、`raw_prompt` 构建、`re_tokenize(...)` 的多模态重建。
- `./verl/verl/utils/opcdvl_multimodal.py`
  crop prompt rebuild、system prompt rebuild、默认 VQA reward helper。
- `./verl/verl/trainer/ppo/ray_trainer.py`
  consolidate 主流程。这里做 privileged branch prompt rebuild 和 same-response reuse。
- `./verl/verl/trainer/ppo/reward.py`
  多模态模式下默认 reward 的装配入口。
- `./verl/verl/trainer/config/ppo_trainer.yaml`
  多模态实验相关配置开关。

## 推荐阅读顺序

后续会话如果要继续改这个项目，建议按这个顺序看：

1. `./README.md`
2. `./scripts/mm_consolidate.sh`
3. `./tools/opcdvl_dataset_tools.py`
4. `./verl/verl/utils/opcdvl_multimodal.py`
5. `./verl/verl/utils/dataset/rl_dataset.py`
6. `./verl/verl/trainer/ppo/ray_trainer.py`
7. `./opcd/README.md`

## 修改约束

后续改动必须遵守这些约束：

- 先和 `./opcd` 对比，再决定是否需要保留差异
- 修改代码时要优先“适配框架”，不要“修改框架”
- 优先在脚本、helper、配置、数据入口、数据重建逻辑里解决问题
- 如果必须改 trainer 主线，只允许做最小、语义保持的补丁
- same-response reuse 是硬约束，不能破坏
- reverse KL 是硬约束，不能改成另一套 actor 目标
- 不修改 `./opcd` 子模块内容
- 文档和说明统一使用相对路径
- 不把临时数据、临时分析 markdown、测试缓存重新带回仓库

## 常见判断标准

如果不确定一个改动该不该做，先问这几个问题：

1. 这个改动是不是为了让 prepared 多模态数据更稳定地接入现有主线？
2. 能不能先在 `./scripts/mm_consolidate.sh`、`./tools/opcdvl_dataset_tools.py` 或 `./verl/verl/utils/opcdvl_multimodal.py` 解决？
3. 会不会影响 same-response reuse、reverse KL 或 consolidate 主语义？
4. 相对 `./opcd`，这是不是必要差异？

如果这几个问题里有两个以上答不上来，就先不要扩改框架。
