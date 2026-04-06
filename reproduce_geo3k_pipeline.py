import datasets
import pyarrow.parquet as pq

print("1. 正在加载官方 Geometry3k 数据集 (仅取前 5 条演示以加快处理)...")
# 为了减少依赖和下载等待，我们只取前五条演示
dataset = datasets.load_dataset("hiyouga/geometry3k", split="train[:5]")

print("2. 正在将其转换为 VERL 图文交织格式...")
instruction_following = (
    r"You FIRST think about the reasoning process as an internal monologue and then provide the final answer. "
    r"The reasoning process MUST BE enclosed within <think> </think> tags. The final answer MUST BE put in \boxed{}."
)

def process_fn(example, idx):
    problem = example["problem"]
    # 将原始问题和指令拼接成 user prompt，如果文本里有 <image> 会在模型训练时自动被拦截处理
    prompt = problem + " " + instruction_following
    answer = example["answer"]
    
    # 获取最核心的多模态数据（PIL Images 列表）
    images = example["images"]

    data = {
        "data_source": "hiyouga/geometry3k",
        "prompt": [
            {
                "role": "user",
                "content": prompt,
            }
        ],
        # 将原生 PIL 图片列表直接赋值给列，转 Parquet 时自动处理二进制序列化
        "images": images,
        "ability": "math",
        "reward_model": {"style": "rule", "ground_truth": answer},
        "extra_info": {
            "split": "train",
            "index": idx,
            "answer": answer,
            "question": problem,
        },
    }
    return data

# 清除原始列，仅保留映射后的 VERL 规范列
columns_to_remove = dataset.column_names
processed_dataset = dataset.map(process_fn, with_indices=True, remove_columns=columns_to_remove)

output_file = "geo3k_mini_train.parquet"
print(f"3. 正在自动将非结构化多模态特征保存至 {output_file}...")
processed_dataset.to_parquet(output_file)

print("\n4. ================= 结果验证 =================")
table = pq.read_table(output_file)
print("【生成的 Parquet Schema (注意 images 的 binary 存放格式)】\n")
for field in table.schema:
    print(f"- {field.name}: {field.type}")

first_row = table.to_pylist()[0]
print("\n【第一条数据的 Prompt】")
print(first_row["prompt"])

print(f"\n【第一条数据的 Images 列对象数量】: {len(first_row['images'])}")
print("【第一条数据的 Image 数据片段 (Bytes前50位)】:")
print(first_row["images"][0]["bytes"][:50])
print("\n--> 测试处理流转成功。不需要写繁琐的文件句柄打开和手工序列化。")
