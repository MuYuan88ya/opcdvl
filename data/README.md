# Local Data Root

`./data` 是 `OPCDVL` 当前默认的数据根目录。

推荐目录：

```text
./data/muyuho/opcdmini/
  prepared/
    train.parquet
    val.parquet
  images/
    original_images/
    crop/
```

推荐的数据准备方式是直接从 Hugging Face 下载：

```bash
uv run --no-project --with huggingface_hub python ./tools/opcdvl_dataset_tools.py download \
  --output-dir ./data/muyuho/opcdmini \
  --repo-id muyuho/opcdmini
```

这个命令会下载 prepared parquet 和图像压缩包，自动解压，并在解压完成后删除压缩包。

数据 payload 默认不提交到 Git。
