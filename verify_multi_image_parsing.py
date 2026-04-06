import os
import re
import datasets
from PIL import Image

def generate_multi_image_data():
    print("1. 生成两张随机颜色的假图片...")
    img1 = Image.new('RGB', (100, 100), color = 'red')
    img2 = Image.new('RGB', (100, 100), color = 'blue')

    prompt_text = (
        "看下面这两张图片。\n图1: <image>\n图2: <image>\n哪张是红色的？\n<think>\n "
    )

    data = {
        "data_source": "dummy_multi_image",
        "prompt": [
            {
                "role": "user",
                "content": prompt_text,
            }
        ],
        "images": [img1, img2],  # 注意：这里直接传入列表即可
        "ability": "math",
        "reward_model": {"style": "rule", "ground_truth": "图1"},
        "extra_info": {
            "split": "train",
            "index": 0,
            "answer": "图1",
        },
    }
    
    # 包装成 huggingface dataset，并且保存为 parquet
    ds = datasets.Dataset.from_list([data])
    output_path = "dummy_multi_image.parquet"
    ds.to_parquet(output_path)
    print(f"2. Parquet 文件已保存到 {output_path}")
    return output_path

# 完全提取自 verl/verl/utils/dataset/rl_dataset.py 的核心函数：_build_messages
def verl_build_messages(example, prompt_key="prompt", image_key="images", video_key="videos"):
    print("3. 【模拟 VERL 加载逻辑】正在解析...")
    messages = example.pop(prompt_key)

    if image_key in example or video_key in example:
        for message in messages:
            content = message["content"]
            content_list = []
            
            # 使用正则切割
            segments = re.split("(<image>|<video>)", content)
            segments = [item for item in segments if item != ""]
            
            for segment in segments:
                if segment == "<image>":
                    content_list.append({"type": "image"})
                elif segment == "<video>":
                    content_list.append({"type": "video"})
                else:
                    content_list.append({"type": "text", "text": segment})

            message["content"] = content_list

    return messages

if __name__ == "__main__":
    parquet_path = generate_multi_image_data()
    
    # 重新从 parquet 加载
    ds_loaded = datasets.load_dataset("parquet", data_files=parquet_path, split="train")
    row = ds_loaded[0]
    
    print("\n========= VERL 读取侧验证 =========")
    print(f"读取到的图片列表数量 (应该为 2) -> {len(row['images'])}")
    
    # 执行 VERL 解析逻辑
    messages = verl_build_messages(row)
    
    import json
    print("\nVERL 数据集最终发送给模型处理器的 format message:")
    print(json.dumps(messages, ensure_ascii=False, indent=2))
    print("\n✅ 验证完毕，双图成功在保留原有文本结构下被切分为多字典对象！")
