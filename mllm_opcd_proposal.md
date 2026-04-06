# 基于 OPCD 架构的视觉多模态特权信息蒸馏 (Vision-OPCD) 实施方案

## 1. 研究动机 (Motivation)

在多模态大型语言模型（MLLM）的发展中，虽然模型在处理全局图像时展现了惊人的能力，但在面对**细粒度场景（如密集人群查找、超高分辨率文档理解、复杂图表分析）**时，常常会产生严重的幻觉或由于注意力失焦而回答错误。

人类在解决这类视觉问题时，往往依赖于**“注意力聚焦 (Attention Cropping/Highlighting)”**。若能在推理阶段显式地给 MLLM 提供局部裁剪图 (Crop) 或画了红框的引导图 (Bounding Box Highlight)，模型的准确率会获得质的飞跃。然而，在实际零样本（Zero-Shot）应用中，用户通常只会提供一张干净的全局原图，MLLM 无法自动获得这种“特权视觉引导”。

**核心设想：** 利用在线上下文蒸馏（On-Policy Context Distillation），将“观察红框/局部特写图”的**特权解题能力（Teacher）**，无缝蒸馏给“只能观察全局原图”的**正常解题能力（Student）**。
通过这种方式，学生模型能够在不输入任何显式红框和坐标的情况下，在自己的网络权重中内化出“自动寻找并聚焦关键区域”的隐式注意力能力。

---

## 2. 核心算法设计与数学自洽性

本项目将严格沿用微软 OPCD 论文的 **在线 Reverse KL 散度** 计算框架，但在输入模态上进行非对称改造：

1.  **学生模型（Actor）**：只被允许看见**原始全局图 ($I_{full}$)**。它需要在此基础上面对提问 ($x$) 展开思考并生成探索性的解答轨迹 ($y$)。
2.  **教师模型（Ref Policy）**：被赋予**特权图 ($I_{priv}$)**（该图是基于 Ground Truth 坐标，在目标物体上画了显著红框，或者直接 Crop 放大的高清局部特征）。教师模型在学生生成的同一条解答轨迹 ($y$) 上给出“开了天眼”后的权威对数概率。
3.  **对齐目标**：将原本针对文本 Context 的对齐，平移为对于特权视觉流的对齐：
    $$D_{KL}\Big(P_{\theta}(y | I_{full}, x) \;\Big|\Big|\; P_{ref}(y | I_{priv}, x)\Big)$$

**理论优势在于**：这不仅能纠正学生模型解答错误时的长尾偏差（解决暴露偏差），由于 KL 对齐是在逐 Token 级别进行的，在遇到涉及关键视觉特征的描述时，带有特权图的老师会给出极高置信度，从而强迫学生模型（瞎子摸象状态）调整对应的隐层去激活特定方位的图像 Token。

---

## 3. 架构依赖与代码库契合度分析

为什么强烈建议在现有的由 `verl` 构建的 `opcd` 代码库上直接开刀？因为契合度达到了惊人的 **100%**：

*   **天然的多模态张量通道**：当前的 `opcd` 仓库及其绑定的 `verl` 底层，在 `dp_actor.py` 和 `mcore` 模型前向接口中，已经显式支持了 `pixel_values`（图象张量）和 `multi_modal_inputs` 字典。这意味着，从 Dataloader 到 FSDP 多机调度，再到大模型推理，图片流转的基础设施是现成的。
*   **Prompt 与 Response 的物理隔离**：本方案最大的挑战在于“师生看不同的图，但要对齐相同的文字输出”。在 `opcd` 代码库 (`ray_trainer.py`) 中，KL 散度的 `response_mask` 巧妙地屏蔽了所有 Prompt（包含图象）部分的梯度惩罚。
    *   `torch.cat([prompts_with_exp, responses], dim=-1)` 这一核心张量拼接只发生在文本 ID 层。图像张量 `pixel_values` 独立挂载在 Batch 字典的最外侧，互不干扰！**无论老师和学生的图片 Token 数量是否经过 Crop 而变得不一致，都不会影响后续回复文本序列的对齐运算。**

---

## 4. 详细实施路线与源码魔改点 (Implementation Plan)

### Step 1: 多模态双路数据集引擎 (Data Engine)
目前该代码库解析的是纯文本的 Parquet。需要重写或外挂一个新的 DataLoader。
*   **开发内容**：基于开源数据集（如 RefCOCO, DocVQA 或 ChartQA），提取带有 Bounding Box 的条目。
*   **数据流出格式**：
    每一个 Mini-batch 返回不仅包含提问 `q` 与答案 `a`，还要构建特制的张量输入包：
    1.  `student_multi_modal_inputs`: 经过基座模型视觉编码器（如 CLIP/SigLIP）处理的全局原图张量。
    2.  `teacher_multi_modal_inputs`: 经过 OpenCV 画上红框后，再被编码器处理出的特权图象张量。

### Step 2: 核心分流手术 (Inject into `ray_trainer.py`)
这是最直接深入的源码魔改。在 `verl/trainer/ppo/ray_trainer.py` 生成和对齐阶段：

```python
# ================= 魔改片段 (ray_trainer.py) =================

# 1. 向 Actor 放行学生包裹，获取轨迹
gen_batch = batch.clone()
# (将外层 Data_loader 切分出的学生全局特征填入模型原生接口的 key)
gen_batch.batch["multi_modal_inputs"] = batch.batch.pop("student_multi_modal_inputs")
gen_batch_output = self.actor_rollout_wg.generate_sequences(gen_batch)

# 2. 构造只属于 Teacher 的批次包裹
batch_with_exp = batch.clone()
# (将特权特征填入给 Teacher)
batch_with_exp.batch["multi_modal_inputs"] = batch.batch.pop("teacher_multi_modal_inputs")

# 3. 缝合动作 (不动原代码): 仅文本 ID 缝合
seq_with_exp = torch.cat([prompts_with_exp, responses], dim=-1)
batch_with_exp.batch["input_ids"] = seq_with_exp

# ================= ===================================
```
此后，原版的 `compute_log_prob` (学生) 和 `compute_ref_log_prob` (老师) 被调用时，将会各自自动抽取自己对应的 `multi_modal_inputs` 进行多模态大模型的标准 Forward Pass。

### Step 3: FSDP 与 vLLM 联合调试
*   多模态模型（如 Qwen2-VL 或 LLaVA）在部署 vLLM 生成端和 PyTorch 训练端时，参数切分可能存在差异。需要保证初始化 `actor_rollout_wg` 时，视觉权重被正确通过 FSDP 同步并加载。

---

## 5. 实施关键节点 (Key Milestones)

整个研发按“由浅入深”可拆分为四个必须攻克的关键里程碑：

| 节点阶段 | 目标代号 | 详细描述与判别标准 | 预计耗时 |
| :--- | :--- | :--- | :--- |
| **Milestone 1** | **单卡 VLM 前后向通路打通** | 在目前的 `opcd/verl` 的环境内。不修改任何对齐逻辑，强行使用 `run_qwen2_5_vl-7b.sh` 单独跑通一次完整的 Rollout -> PPO Loss -> Backward 管线。确信 `pixel_values` 张量不会报 OOM 或分布式通信错误。 | *研发期 1: 扫清底座* |
| **Milestone 2** | **双图 Parquet 数据流构建** | 基于 `datasets` 库，独立预处理（Offline）构造 5000 条包含 `[全局图, 画框图, Prompt]` 组成的数据集样本。并写一个小测试，保证取出的字典结构无误。 | *研发期 2: 特权伪造* |
| **Milestone 3** | **Trainer 核心拦截与双路分发** | 在 `ray_trainer.py` 中实施 **Step 2** 当中的重型手术。这一步的标志性成功是：打印日记，确切确认 Actor 收到了大小为 $O_1$ 的局部视觉 Token，而 Reference 确实吃到了大小为 $O_2$ 的包含红框的视觉 Token，且 Loss 计算时，维度完全不崩溃（因为 Response 长度强一致）。 | *研发期 3: 架构耦合* |
| **Milestone 4** | **多机联调与微调验证 (E2E)** | 真正的成果收获期。将该机制在 8x H100 等集群上跑通 3-5 个 Epochs。抽取微调后的学生模型权重进行基准测试，观察在盲视图任务上，是否超越了传统 SFT 的效果，真正具备了“心眼”。 | *总结期 4: 指标冲刺* |

---

## 6. 预期难点与避坑指南 (Troubleshooting Risk)
1. **视觉 Token 长度溢出与对齐**：某些多模态模型 (如 Qwen2-VL) 支持动态分辨率，此时 `pixel_values_teacher` 与 `pixel_values_student` 的张量形状截然不同。然而由于 PPO 更新的 `kl_density` 完全剥离并掩盖了 Prompt 位置（`response_mask` 保证不计算 Prompt 损失），只要大家生成的后续 `output_ids` 尺寸一样大，就不会在底层的 Logprobs Tensor 维度聚合上爆出 Shape Mismatch 错误！（此设计是该链路能跑通的第一大前提）。
2. **Teacher 生成显存骤增**：虽然省去了计算全词表，但 Teacher 毕竟进行了一次大图片的前向传播，其 KV Cache 也会吃掉庞大显存，建议在第一期使用 3B 量级的 VLM（如 Llama-3.2-11B-Vision 或 Qwen2-VL-2B）做冷启动试验。
