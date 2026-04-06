# VERL 视觉编码器 (Vision Encoder) 处理机制分析报告

在强化学习 (PPO/GRPO) 的训练和采样过程中，多模态模型 (MLLM) 的 Vision Encoder 需要在不同的组件中流转。根据对 VERL 核心源码的分析，其对视觉编码器的处理在 **Actor（训练节点）**和 **Rollout（采样节点）**有着截然不同的分工逻辑：

---

## 1. Actor 阶段 (训练计算与反向传播)

在 Actor 中，主要目标是计算每个微批次 (micro_batch) 的 `log_probs` 和 `entropy`，并进行梯度的反向传播。VERL 的 Actor 将视觉编码前向传播的重任交给了被高度定制化包裹的 HuggingFace 原生模型（如 `qwen2_vl.py`）。

### 1.1 数据透传机制
`dp_actor.py` 处理微批次时，发现批次数据中有 `multi_modal_inputs`（例如包含 `pixel_values`, `image_bound`, `image_grid_thw`），就会将其解包为 `**multi_modal_inputs` 并传给 Actor 模型 (`self.actor_module`)。

### 1.2 视觉特征的计算与文本拼接
我们以 `models/transformers/qwen2_vl.py` 为例，查看它是如何处理 Vision Encoder：
```python
if pixel_values is not None: # 如果有图像输入
    pixel_values = pixel_values.type(self.visual.get_dtype())
    # 1. 明确调用 Vision Encoder (self.visual) 提取图像特征
    image_embeds = self.visual(pixel_values, grid_thw=image_grid_thw)
    
    # 2. 从 input_ids 中定位 <|image_pad|> 占位符的位置
    image_mask = (input_ids == self.config.image_token_id).unsqueeze(-1).expand_as(inputs_embeds)
    
    # 3. 将计算出的视觉特征 (image_embeds) 散布 (masked_scatter) 到文本输入的 Embedding 向量矩阵中
    inputs_embeds = inputs_embeds.masked_scatter(image_mask, image_embeds)
```
**梯度更新（是否冻结？）**：
VERL 源码中**并没有在 FSDP 和 Actor 初始化级别强行干预或冻结 Vision Encoder 的权重** (`requires_grad=False`)。这意味着：
- 如果你的基座模型在 HuggingFace 设置上没有冻结 Vision Encoder，那么 **PPO/GRPO 训练时，梯度是可以回传给 Vision Encoder 并更新视觉权重的**（完全的 End-to-End 训练）。
- 由于视觉 Encoder 和 LLM 主干全部被打包在 FSDP / Megatron 下，它的显存切分和并行运算规则和主模型一致。

---

## 2. Rollout 阶段 (环境交互与推理采样)

在 Rollout 阶段，主要目标是并行生成大量回答 (Responses) 作为经验去训练 Actor，因此其对推理速度要求极高，不能复用 Actor 的结构。VERL 将此完全卸载给了专用于推理的引擎 (如 vLLM)。

### 2.1 数据包装机制
在 `workers/rollout/vllm_rollout/vllm_rollout_spmd.py` 中：
```python
if "multi_modal_data" in non_tensor_batch:
    vllm_inputs = []
    for raw_prompt_ids, multi_modal_data in zip(non_tensor_batch.pop("raw_prompt_ids"), non_tensor_batch.pop("multi_modal_data")):
        # 将文本 Token 和多模态字典合并为一个 vllm_inputs
        vllm_inputs.append({"prompt_token_ids": raw_prompt_ids, "multi_modal_data": multi_modal_data})
```

### 2.2 vLLM/SGLang 完全接管视觉推理
VERL 将格式化后的 `{"prompt_token_ids": xxx, "multi_modal_data": {"image": [PIL_images|Tensors]}}` 原封不动传递给 `vllm.LLM.generate()` 或 `sglang`。
这意味着：
- **Rollout 自己并不包含任何 Vision Encoder 的前向计算代码**。
- **vLLM / SGLang 接管了视觉部分的推理**。这些高性能推理引擎内部会维护独立的 Vision Encoder 权重参数，并在接收到 `multi_modal_data` 时，自发进行图像编码并构建 KV-Cache。
- 为了保持 Rollout 的 Vision 权重与 Actor 中被更新的 Vision 权重一致，VERL 利用引擎内部机制周期性地将 Actor（FSDP/Megatron）的权重参数广播同步到 vLLM/SGLang 的 Worker 中。

---

## 结论

- **在 Actor 中**：VERL 保留并修改了基座模型（如 `qwen2_vl`）的 Transformer Forward 结构，明确调用 `self.visual` (Vision Encoder) 生成 Embeddings 并利用 `masked_scatter` 和文本词向量缝合。允许梯度全量回传（可微调视觉骨干）。
- **在 Rollout 中**：VERL 将多模态预处理解耦，仅仅向 vLLM / SGLang 推理引擎发送多模态字典，由外部推理框架内部自带的 Vision Encoder 模块负责高效的前向计算。
