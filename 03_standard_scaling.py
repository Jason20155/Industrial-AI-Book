"""算法3：特征标准化。

在项目6目录运行：
python algorithms/03_standard_scaling.py --config configs/public.yaml
结果保存在 output/algorithms/03_standard_scaling/summary.json。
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
    """按训练集各列的均值和总体标准差变换三个子集，返回尺度诊断量。"""
    parts = split_data(load_dataset(config), config)
    train = parts["train"].drop(columns="fault_class")
    # 输入形状 (训练样本数, 27)，按列统计后得到两个长度为27的向量。
    x = train.to_numpy(dtype=float)
    mean = x.mean(axis=0)
    std = x.std(axis=0, ddof=0)
    # 常数列中心化后为零；把除数设为1可避免除零。
    scale = np.where(std == 0, 1.0, std)
    report = {}
    for key, part in parts.items():
        values = part[train.columns].to_numpy(dtype=float)
        # 广播沿行复用训练统计量，不在验证集或测试集重新拟合。
        z = (values - mean) / scale
        report[key] = {
            "finite_rate": float(np.isfinite(z).mean()),
            "first_feature_mean": float(z[:, 0].mean()),
            "first_feature_std": float(z[:, 0].std()),
        }
    return report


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
