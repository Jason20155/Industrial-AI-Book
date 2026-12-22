"""算法4：训练集随机过采样。"""

import argparse
import json
import sys
from pathlib import Path

CASE_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(CASE_ROOT))
from src.pipeline import (
    load_config,
    load_dataset,
    random_oversample,
    split_data,
)


def main() -> None:
    """独立运行当前算法并保存可复核的中间结果。"""
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--config", type=Path, default=CASE_ROOT / "configs/public.yaml"
    )
    config = load_config(parser.parse_args().config)
    frame = load_dataset(config)
    features = [column for column in frame if column != "fault_class"]
    output = CASE_ROOT / "output/algorithms" / "04_random_oversampling"
    output.mkdir(parents=True, exist_ok=True)
    split = split_data(frame, config)["train"]
    _, labels = random_oversample(
        split[features], split["fault_class"], int(config["random_seed"])
    )
    payload = {str(key): int(value) for key, value in labels.value_counts().items()}
    (output / "summary.json").write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(payload, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
