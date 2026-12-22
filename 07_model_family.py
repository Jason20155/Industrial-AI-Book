"""算法7：分类模型族。"""

import argparse
import json
import sys
from pathlib import Path

CASE_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(CASE_ROOT))


def main() -> None:
    """独立运行当前算法并保存可复核的中间结果。"""
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--config", type=Path, default=CASE_ROOT / "configs/public.yaml"
    )
    output = CASE_ROOT / "output/algorithms" / "07_model_family"
    output.mkdir(parents=True, exist_ok=True)
    payload = {
        "models": [
            "logistic_regression",
            "rbf_svm",
            "random_forest",
            "hist_gradient_boosting",
        ]
    }
    (output / "summary.json").write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(payload, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
