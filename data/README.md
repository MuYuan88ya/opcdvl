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

如果你已经在 sibling 仓库里准备好了数据，可以执行：

```bash
python ./tools/opcdvl_dataset_tools.py mirror \
  --source-dir ../opcdimage/data/muyuho/opcdmini \
  --output-dir ./data/muyuho/opcdmini
```

如果本地只有图像归档，再执行：

```bash
python ./tools/opcdvl_dataset_tools.py materialize \
  --data-dir ./data/muyuho/opcdmini
```

数据 payload 默认不提交到 Git。
