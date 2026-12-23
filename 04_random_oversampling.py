"""算法4：随机过采样。

在项目6目录运行：
python algorithms/04_random_oversampling.py --config configs/public.yaml
结果保存在 output/algorithms/04_random_oversampling/summary.json。
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np

CASE_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(CASE_ROOT))
from src.pipeline import load_config, load_dataset, split_data


def calculate(config: dict) -> dict:
    """仅扩充训练集，返回各类样本数、补样数量和特征矩阵形状。"""
    train = split_data(load_dataset(config), config)["train"]
    rng = np.random.default_rng(int(config["random_seed"]))
    labels = train["fault_class"]
    counts = labels.value_counts()
    desired = int(counts.max())
    rows = []
    added = {}
    for label, count in counts.items():
        # 记录原始行索引。少数类只补足差额，多数类保留原有样本。
        available = labels.index[labels == label].to_numpy()
        needed = desired - int(count)
        added[str(label)] = needed
        extra = rng.choice(available, size=needed, replace=True)
        rows.extend(available.tolist())
        rows.extend(extra.tolist())
    rng.shuffle(rows)
    # 用同一组索引选取完整记录，避免特征与标签错位。
    sampled = train.loc[rows].reset_index(drop=True)
    x = sampled.drop(columns="fault_class")
    y = sampled["fault_class"]
    return {
        "added": added,
        "shape": list(x.shape),
        "counts": y.value_counts().sort_index().to_dict(),
    }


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
