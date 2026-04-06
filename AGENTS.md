# OPCDVL Session Guide

## 项目定位

`OPCDVL` 是一个建立在原版 `OPCD` 之上的最小多模态实验分支。

- 原版基线在 `./opcd`
- 当前根目录是实验分支
- 任何后续会话都应优先把 `./opcd` 当成只读参考基线

这个仓库的目标不是重构训练框架，而是验证：

1. 原本的 `OPCD` consolidate 主线是否可以直接承载多模态实验
2. 特权信息是否可以从纯文本 system prompt 推广到视觉 crop
3. 在不改变核心训练语义的前提下，是否能用最小差异接入多模态数据

## 核心实验思想

默认实验模式是 `crop`。

直观上：

- student 看原图
- privileged 分支看 crop 图
- 两个分支共享同一条 student 采样出来的 response
- privileged 分支只用于打分 / 对齐，不单独 rollout

兼容模式是 `system_prompt`。

直观上：

- student 路径保持原样
- privileged 分支只是在 `raw_prompt` 前面插入 system message
- 图像保持不变

这两个模式共用同一条主线，训练目标不变：

- same-response reuse 是硬约束
- no privileged rollout 是硬约束
- reverse KL 是 actor 目标，不改成 PPO reward 优化

## 当前最重要的代码路径

### 1. 数据侧

- `./verl/verl/utils/dataset/rl_dataset.py`

这里负责两件事：

- 让 `raw_prompt` 中保留真实多模态 payload，而不是只保留 `<image>` 占位
- 让 `re_tokenize(...)` 在 `processor` 存在时重建：
  - `input_ids`
  - `attention_mask`
  - `position_ids`
  - `raw_prompt_ids`
  - `multi_modal_inputs`

### 2. 特权分支重建

- `./verl/verl/trainer/ppo/ray_trainer.py`
- `./verl/verl/utils/opcdvl_multimodal.py`

这里负责：

- 从 `raw_prompt` 重建 privileged prompt
- `crop` 模式下只替换图像 payload
- `system_prompt` 模式下只插入 system message
- 保证 privileged 分支和 student 分支共用同一条 response

### 3. Reward / Validation

- `./verl/verl/trainer/ppo/reward.py`
- `./verl/verl/trainer/ppo/ray_trainer.py`

这里负责：

- 多模态模式默认从 `reward_model.ground_truth` 做 VQA 风格打分
- validation 不再强绑定 `medmcqa` / `safety` 文本解析逻辑

### 4. 配置与入口

- `./verl/verl/trainer/config/ppo_trainer.yaml`
- `./scripts/mm_consolidate.sh`

新增的关键配置是：

- `trainer.multimodal_enabled`
- `trainer.privileged_mode`
- `trainer.crop_image_key`
- `trainer.use_multimodal_reward`

## 推荐的阅读顺序

如果后续会话要继续改这个项目，推荐按这个顺序读：

1. `./README.md`
2. `./scripts/mm_consolidate.sh`
3. `./verl/verl/utils/opcdvl_multimodal.py`
4. `./verl/verl/utils/dataset/rl_dataset.py`
5. `./verl/verl/trainer/ppo/ray_trainer.py`
6. `./verl/verl/trainer/ppo/reward.py`
7. `./opcd/README.md`

## 约束

后续改动必须遵守这些约束：

- 先和 `./opcd` 对比，再修改当前根目录代码
- 优先做“适配框架”的局部改动，不做“修改框架”的大范围重构
- 优先改 helper、config、脚本、数据重建逻辑
- 如果必须改 trainer 主线，只做最小、语义保持的补丁
- 不要改 `./opcd` 子模块内容
- 文档、说明、脚本示例统一使用相对路径，不使用绝对路径
- 不要再添加分析型 markdown、临时脚本、临时数据、测试缓存到仓库
- 新功能如果不是当前实验主线的一部分，先不要引入

## 当前保留的实验边界

当前仓库只覆盖：

- on-policy consolidate
- 单路多模态 + crop 特权
- `system_prompt` 兼容模式

当前没有承诺完整覆盖：

- off-policy parity
- textgame 多模态化
- 新的平行 trainer 体系

## 常见判断标准

如果你在后续会话里不确定一个改动该不该做，可以用这几个问题判断：

1. 这个改动是不是为了让多模态实验接入原有 `OPCD` 主线？
2. 能不能先在 `./verl/verl/utils/opcdvl_multimodal.py` 或脚本层解决？
3. 会不会破坏 same-response reuse、reverse KL、或 consolidate 主线语义？
4. 相对 `./opcd`，这是不是必要差异？

只要这四个问题里有两个以上答不上来，就先不要扩改框架。
