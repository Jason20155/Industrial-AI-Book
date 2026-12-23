"""算法5：主成分分析。

在项目6目录运行：
python algorithms/05_pca.py --config configs/public.yaml
结果保存在 output/algorithms/05_pca/summary.json。
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
from sklearn.preprocessing import StandardScaler

CASE_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(CASE_ROOT))
from src.pipeline import load_config, load_dataset, split_data


def calculate(config: dict) -> dict:
    """提取三个主成分，返回训练集解释方差比例和验证集投影形状。"""
    parts = split_data(load_dataset(config), config)
    train = parts["train"].drop(columns="fault_class")
    scaler = StandardScaler()
    z = scaler.fit_transform(train)
    # 行为样本，列为特征。样本协方差矩阵形状为 (27, 27)。
    centered = z - z.mean(axis=0)
    cov = centered.T @ centered / (len(z) - 1)
    # eigh 适用于实对称矩阵，默认按特征值从小到大排列。
    values, vectors = np.linalg.eigh(cov)
    order = np.argsort(values)[::-1]
    top = order[:3]
    axes = vectors[:, top]
    total = values.sum()
    if total <= 0:
        raise ValueError("训练特征没有可解释的方差")
    ratio = values[top] / total
    # 验证样本仅做变换，复用训练集的缩放器和投影方向。
    val = scaler.transform(parts["validation"][train.columns])
    projected = (val - z.mean(axis=0)) @ axes
    return {
        "explained_variance_ratio": ratio.tolist(),
        "cumulative_ratio": float(ratio.sum()),
        "validation_shape": list(projected.shape),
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
