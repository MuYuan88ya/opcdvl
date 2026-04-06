from __future__ import annotations

import argparse
import ast
import json
import shutil
import tarfile
from pathlib import Path
from typing import Any


def is_missing_value(value: Any) -> bool:
    if value is None:
        return True
    if isinstance(value, (list, dict, str, bytes, bytearray)):
        return False
    try:
        import pandas as pd

        return bool(pd.isna(value))
    except Exception:
        return False


def parse_list(value: Any, field_name: str) -> list[Any]:
    if isinstance(value, list):
        return value
    if hasattr(value, "tolist") and not isinstance(value, (str, bytes, bytearray)):
        parsed = value.tolist()
        if isinstance(parsed, list):
            return parsed
    if isinstance(value, str):
        stripped = value.strip()
        if not stripped:
            raise ValueError(f"{field_name} must not be empty.")
        parsed = ast.literal_eval(stripped)
        if not isinstance(parsed, list):
            raise TypeError(f"{field_name} must be a list, got {type(parsed)}")
        return parsed
    raise TypeError(f"{field_name} must be a list-like value, got {type(value)}")


def parse_dict(value: Any, field_name: str) -> dict[str, Any]:
    if isinstance(value, dict):
        return value
    if hasattr(value, "items"):
        return dict(value)
    if isinstance(value, str):
        stripped = value.strip()
        if not stripped:
            raise ValueError(f"{field_name} must not be empty.")
        parsed = ast.literal_eval(stripped)
        if not isinstance(parsed, dict):
            raise TypeError(f"{field_name} must be a dict, got {type(parsed)}")
        return parsed
    raise TypeError(f"{field_name} must be a dict-like value, got {type(value)}")


def infer_dataset_root(manifest_path: Path) -> Path:
    manifest_path = manifest_path.resolve()
    if manifest_path.parent.name == "prepared":
        return manifest_path.parent.parent
    return manifest_path.parent


def resolve_prepared_files(data_dir: Path) -> tuple[Path, Path]:
    train_file = (data_dir / "prepared" / "train.parquet").resolve()
    val_file = (data_dir / "prepared" / "val.parquet").resolve()
    if not train_file.exists() or not val_file.exists():
        raise FileNotFoundError(
            "Missing prepared parquet files. Expected "
            f"{train_file} and {val_file}."
        )
    return train_file, val_file


def ensure_materialized_images(dataset_root: Path) -> None:
    image_root = dataset_root / "images"
    if (image_root / "original_images").exists() and (image_root / "crop").exists():
        return

    original_archive = dataset_root / "original_images.tar.gz"
    crop_archive = dataset_root / "crop_images.tar.gz"
    if original_archive.exists() or crop_archive.exists():
        raise FileNotFoundError(
            "Dataset images have not been materialized yet. Run "
            "`python ./tools/opcdvl_dataset_tools.py materialize --data-dir <dataset_root>` first."
        )


def resolve_dataset_path(dataset_root: Path, path_str: str) -> Path:
    path = Path(path_str)
    resolved = path if path.is_absolute() else (dataset_root / path)
    resolved = resolved.resolve()
    if not resolved.exists():
        raise FileNotFoundError(f"Missing image file: {resolved}")
    return resolved


def validate_split(
    frame: pd.DataFrame,
    split_name: str,
    dataset_root: Path,
    prompt_key: str,
    image_key: str,
    crop_image_key: str,
    privileged_mode: str,
) -> dict[str, Any]:
    required_columns = {prompt_key, image_key, "reward_model"}
    if privileged_mode == "crop":
        required_columns.add(crop_image_key)

    missing_columns = sorted(required_columns - set(frame.columns))
    if missing_columns:
        raise KeyError(f"{split_name}: missing columns {missing_columns}")

    image_overlap_keys: set[str] = set()

    for row_id, row in enumerate(frame.to_dict("records")):
        prompt = row[prompt_key]
        if not isinstance(prompt, str) or not prompt.strip():
            raise ValueError(f"{split_name}: row {row_id} has an empty prompt.")
        if "<image>" not in prompt:
            raise ValueError(f"{split_name}: row {row_id} prompt must contain <image>.")

        student_images = parse_list(row[image_key], image_key)
        if not student_images:
            raise ValueError(f"{split_name}: row {row_id} requires at least one image in {image_key}.")
        for image_path in student_images:
            resolved = resolve_dataset_path(dataset_root, str(image_path))
            image_overlap_keys.add(str(resolved))

        if privileged_mode == "crop":
            crop_images = parse_list(row[crop_image_key], crop_image_key)
            if not crop_images:
                raise ValueError(f"{split_name}: row {row_id} requires at least one image in {crop_image_key}.")
            for image_path in crop_images:
                resolve_dataset_path(dataset_root, str(image_path))

        reward_model = parse_dict(row["reward_model"], "reward_model")
        ground_truth = reward_model.get("ground_truth")
        if ground_truth is None or str(ground_truth).strip() == "":
            raise ValueError(f"{split_name}: row {row_id} is missing reward_model.ground_truth.")

        extra_info = row.get("extra_info")
        if not is_missing_value(extra_info):
            extra_info = parse_dict(extra_info, "extra_info")
            for key in ("original_image", "crop_image"):
                if key in extra_info and extra_info[key]:
                    resolve_dataset_path(dataset_root, str(extra_info[key]))

    return {
        "rows": len(frame),
        "unique_student_images": len(image_overlap_keys),
    }


def run_validate(args: argparse.Namespace) -> None:
    import pandas as pd

    if args.data_dir is not None:
        train_file, val_file = resolve_prepared_files(Path(args.data_dir).resolve())
    else:
        if args.train_file is None or args.val_file is None:
            raise ValueError("validate requires either --data-dir or both --train-file and --val-file.")
        train_file = Path(args.train_file).resolve()
        val_file = Path(args.val_file).resolve()

    train_root = infer_dataset_root(train_file)
    val_root = infer_dataset_root(val_file)
    ensure_materialized_images(train_root)
    ensure_materialized_images(val_root)

    train_frame = pd.read_parquet(train_file)
    val_frame = pd.read_parquet(val_file)

    train_stats = validate_split(
        train_frame,
        split_name="train",
        dataset_root=train_root,
        prompt_key=args.prompt_key,
        image_key=args.image_key,
        crop_image_key=args.crop_image_key,
        privileged_mode=args.privileged_mode,
    )
    val_stats = validate_split(
        val_frame,
        split_name="val",
        dataset_root=val_root,
        prompt_key=args.prompt_key,
        image_key=args.image_key,
        crop_image_key=args.crop_image_key,
        privileged_mode=args.privileged_mode,
    )

    train_images = {
        str(resolve_dataset_path(train_root, str(parse_list(row[args.image_key], args.image_key)[0])))
        for row in train_frame.to_dict("records")
    }
    val_images = {
        str(resolve_dataset_path(val_root, str(parse_list(row[args.image_key], args.image_key)[0])))
        for row in val_frame.to_dict("records")
    }
    overlap = sorted(train_images & val_images)
    if overlap:
        raise ValueError(f"train/val leakage detected on student images: {overlap[:5]}")

    print(
        json.dumps(
            {
                "train_file": str(train_file),
                "val_file": str(val_file),
                "privileged_mode": args.privileged_mode,
                "train": train_stats,
                "val": val_stats,
                "cross_split_student_image_overlap": len(overlap),
            },
            ensure_ascii=False,
            indent=2,
        )
    )


def run_materialize(args: argparse.Namespace) -> None:
    data_dir = Path(args.data_dir).resolve()
    if not data_dir.exists():
        raise FileNotFoundError(f"Dataset root not found: {data_dir}")

    image_root = data_dir / "images"
    if (image_root / "original_images").exists() and (image_root / "crop").exists():
        print(
            json.dumps(
                {
                    "data_dir": str(data_dir),
                    "original_images": str(image_root / "original_images"),
                    "crop_images": str(image_root / "crop"),
                    "status": "already_materialized",
                },
                ensure_ascii=False,
                indent=2,
            )
        )
        return

    archives = [
        data_dir / "original_images.tar.gz",
        data_dir / "crop_images.tar.gz",
    ]
    missing_archives = [str(path) for path in archives if not path.exists()]
    if missing_archives:
        raise FileNotFoundError(f"Missing required archives: {missing_archives}")

    for archive_path in archives:
        with tarfile.open(archive_path, "r:gz") as handle:
            try:
                handle.extractall(data_dir, filter="data")
            except TypeError:
                handle.extractall(data_dir)

    if not (image_root / "original_images").exists() or not (image_root / "crop").exists():
        raise FileNotFoundError("Archive extraction finished, but the expected images directories were not created.")

    print(
        json.dumps(
            {
                "data_dir": str(data_dir),
                "original_images": str(image_root / "original_images"),
                "crop_images": str(image_root / "crop"),
            },
            ensure_ascii=False,
            indent=2,
        )
    )


def copy_if_exists(src: Path, dst: Path) -> None:
    if not src.exists():
        return
    dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(src, dst)


def copy_tree_if_exists(src: Path, dst: Path) -> None:
    if not src.exists():
        return
    shutil.copytree(src, dst, dirs_exist_ok=True)


def run_mirror(args: argparse.Namespace) -> None:
    source_dir = Path(args.source_dir).resolve()
    output_dir = Path(args.output_dir).resolve()
    if not source_dir.exists():
        raise FileNotFoundError(f"Source dataset root not found: {source_dir}")

    train_file, val_file = resolve_prepared_files(source_dir)
    del train_file, val_file

    output_dir.mkdir(parents=True, exist_ok=True)

    copy_tree_if_exists(source_dir / "prepared", output_dir / "prepared")
    copy_tree_if_exists(source_dir / "images", output_dir / "images")
    copy_if_exists(source_dir / "README.md", output_dir / "README.md")
    copy_if_exists(source_dir / "summary.json", output_dir / "summary.json")

    if args.include_archives:
        copy_if_exists(source_dir / "original_images.tar.gz", output_dir / "original_images.tar.gz")
        copy_if_exists(source_dir / "crop_images.tar.gz", output_dir / "crop_images.tar.gz")

    print(
        json.dumps(
            {
                "source_dir": str(source_dir),
                "output_dir": str(output_dir),
                "prepared_present": (output_dir / "prepared").exists(),
                "images_present": (output_dir / "images").exists(),
                "archives_copied": bool(args.include_archives),
            },
            ensure_ascii=False,
            indent=2,
        )
    )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Dataset checks for OPCDVL prepared multimodal data.")
    subparsers = parser.add_subparsers(dest="command", required=True)

    validate = subparsers.add_parser("validate", help="Validate prepared train/val parquet files.")
    validate.add_argument("--data-dir", type=Path, default=None)
    validate.add_argument("--train-file", type=Path, default=None)
    validate.add_argument("--val-file", type=Path, default=None)
    validate.add_argument("--prompt-key", type=str, default="problem")
    validate.add_argument("--image-key", type=str, default="original_images")
    validate.add_argument("--crop-image-key", type=str, default="crop_images")
    validate.add_argument("--privileged-mode", choices=["crop", "system_prompt"], default="crop")
    validate.set_defaults(func=run_validate)

    materialize = subparsers.add_parser(
        "materialize",
        help="Unpack image archives into images/ so prepared parquet can be consumed directly.",
    )
    materialize.add_argument("--data-dir", type=Path, required=True)
    materialize.set_defaults(func=run_materialize)

    mirror = subparsers.add_parser(
        "mirror",
        help="Copy an existing local dataset root into opcdvl's data directory layout.",
    )
    mirror.add_argument("--source-dir", type=Path, required=True)
    mirror.add_argument("--output-dir", type=Path, required=True)
    mirror.add_argument("--include-archives", action="store_true")
    mirror.set_defaults(func=run_mirror)

    return parser


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
