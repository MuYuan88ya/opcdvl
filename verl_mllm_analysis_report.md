# VERL 多模态 (MLLM) 训练支持分析报告

基于对 `volcengine/verl` 及其本地分支代码的深入分析，VERL 现已原生支持多模态大语言模型（如 Qwen2-VL, MiniCPM-V 等）的强化学习训练（如 PPO, GRPO 等）。以下是 VERL 如何在各个层面上支持 MLLM 训练的具体剖析：

## 1. 数据处理层 (Dataset & Processor)
VERL 在 `verl/utils/dataset/rl_dataset.py` 中扩展了基础的文本数据集，使其能够与 HuggingFace 的 `ProcessorMixin` 无缝结合。
- **多模态数据输入**：接受包含图片 (`<image>`) 和视频 (`<video>`) 占位符的 prompts。
- **`vision_utils.py` 支持**：
  - 提供了 `process_image` 和 `process_video` 方法，从本地或网络加载并预处理像素数据。
  - **动态分辨率与图像切片 (Slice/Patch)**：针对 Qwen2-VL 和 MiniCPM 这种采用可变分辨率的模型，实现了 `slice_image`，将原始图像切片并调整大小为符合模型要求的 Patch 网格 (grid)，并生成对应的 `image_bound`。
- **位置编码支持 (M-ROPE)**：针对 Qwen2-VL 特有的多模态旋转位置编码 (Multimodal Rotary Position Embedding)，在生成 `position_ids` 时调用了 `get_rope_index`，输出带有空间、时间维度的 3D `position_ids` (对应 txt, img, video)。
- 最终，处理好的图像/视频张量被装到字典 `multi_modal_inputs` 和 `multi_modal_data` 中，与 `input_ids` 一起被 collate 送入 DataLoader。

## 2. Actor 与 Rollout 引擎 (Workers & vLLM)
在强化学习环境中的 Actor (生成策略和计算对数概率) 需要特殊适配以传递多模态张量：
- **`dp_actor.py` (Data Parallel Actor)**：
  - 在核心的方法 `_forward_micro_batch` 中，在输入阶段显式提取了 `multi_modal_inputs` (如 `pixel_values`, `image_bound`, `tgt_sizes`) 并解包传给 PyTorch Transformer Model。
  - **MiniCPM 等特定输入支持**：不同于常规特征沿着 batch 维拼接，某些视觉模型需要维持特定的列表输入形式，Actor 对此作了动态分发。
  - **Padding 裁剪适配 (RM-PAD)**：在 `use_remove_padding` 开启时（因 Padding Token 会严重影响计算效率），代码会针对非 Padding token 组成的序列特征偏移量，重新计算对应 `image_bound` 的位置和 `cu_seqlens`，以防视觉 Token 和文本 Token 切分对齐错误。
- **vLLM 第三方集成 ( third_party/vllm )**：
  - VERL 魔改内置了基于 vLLM (版本 `0.5.4` 和 `0.6.3`) 的补丁，用于支持 VLM 视口张量的快速生成 (Rollout)。其支持把多模态张量顺畅地送入分布式的 `vllm/worker.py` 和 `model_runner.py`。

## 3. RL 算法适配层 (PPO/GRPO)
在强化学习层侧，PPO 优化的核心 KLD/Policy Loss 计算逻辑在数学上依然保持着单纯的 Token 级别操作，但是框架对内部数据流转进行了深层改造：
- **跨模块字典传递**：多模态数据会被打包在 `data.non_tensor_batch` 字典中，从而可以安全穿越整个从环境引擎 (Rollout) 采样、到 KLD / Actor 对应模型前向和 Loss Update 的复杂流程中。
- **动态序列折叠 (USP & Dynamic BSZ)**：在 `main_ppo.py` 中，框架支持对携带多模态输入的序列进行基于 `max_token_len` 的重新分包 (`rearrange_micro_batches`)，确保在 Ulysses Sequence Parallelism (USP) 切分开启下，被拆散分布计算的多模态特征能够在需要 Loss 合成的地方自动复原且不会发生张量错乱。

## 总结
总体来看，VERL 对 MLLM 的支持采取了**“在数据预处理端解包多模态信息，在推理和 Actor 前向计算时透传视觉张量”**的设计架构：
1. **网络通信**：依然完美继承了针对文本 LLM 的高效通信机制 (如 Ulysses SP, FSDP)。
2. **特定的编码支持**：通过 `vision_utils.py` 和各模型特定的文件 (`qwen2_vl.py`) 实现特定视觉编码切片与解包协议。
3. **分工明确**：把 Rollout 和 Generation 的任务交给了支持多模态魔改版 vLLM，把 KLD / Reward / Actor 的相关梯度收集和 Loss 计算交给了能够无缝透传视觉 Token Embedding 的修改版 Actor。 
这种设计能在不改变核心 PPO/GRPO 数理形态的情况下，通过微调张量流转通道，便可平滑支持 Qwen2-VL, MiniCPM 等前缀多模态模型的高效强化学习。
