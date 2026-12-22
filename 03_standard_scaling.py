"""算法3：标准化。"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
from sklearn.preprocessing import StandardScaler

CASE_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(CASE_ROOT))
from src.pipeline import (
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
    features = [column for column in frame if column != "fault_class"]
    output = CASE_ROOT / "output/algorithms" / "03_standard_scaling"
    output.mkdir(parents=True, exist_ok=True)
    scaled = StandardScaler().fit_transform(frame[features])
    payload = {"finite_rate": float(np.isfinite(scaled).mean())}
    (output / "summary.json").write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(payload, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
