"""算法6：类别权重。

在项目6目录运行：
python algorithms/06_class_weight.py --config configs/public.yaml
结果保存在 output/algorithms/06_class_weight/summary.json。
"""

import argparse
import json
import sys
from pathlib import Path

CASE_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(CASE_ROOT))
from src.pipeline import LABEL_NAMES, load_config, load_dataset, split_data


def calculate(config: dict) -> dict:
    """由原始训练标签计算逆频率权重，返回类别编号与权重的映射。"""
    train = split_data(load_dataset(config), config)["train"]
    counts = train["fault_class"].value_counts()
    n = len(train)
    k = len(LABEL_NAMES)
    weights = {}
    for label in range(k):
        count = int(counts.get(label, 0))
        if count == 0:
            raise ValueError(f"训练集缺少类别 {label}，无法估计权重")
        # 每类的权重总和为 N/K。若七类已经等量，各权重均为1。
        weight = n / (k * count)
        weights[str(label)] = weight
    return weights


def main() -> None:
    """读取 YAML 配置，执行算法并将结果以 UTF-8 编码保存。"""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--config",
        type=Path,
        default=CASE_ROOT / "configs/public.yaml",
        help="项目配置文件路径",
    )
    config = load_config(parser.parse_args().config)
    result = calculate(config)
    folder = CASE_ROOT / "output/algorithms" / Path(__file__).stem
    folder.mkdir(parents=True, exist_ok=True)
    text = json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False)
    (folder / "summary.json").write_text(text + "\n", encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
