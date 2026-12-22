"""算法6：类别权重。"""

import argparse
import json
import sys
from pathlib import Path

CASE_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(CASE_ROOT))
from src.pipeline import (
    LABEL_NAMES,
    load_config,
    load_dataset,
)


def main() -> None:
    """独立运行当前算法并保存可复核的中间结果。"""
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--config", type=Path, default=CASE_ROOT / "configs/public.yaml"
    )
    config = load_config(parser.parse_args().config)
    frame = load_dataset(config)
    output = CASE_ROOT / "output/algorithms" / "06_class_weight"
    output.mkdir(parents=True, exist_ok=True)
    payload = {
        str(key): float(len(frame) / (len(LABEL_NAMES) * count))
        for key, count in frame["fault_class"].value_counts().items()
    }
    (output / "summary.json").write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(payload, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
