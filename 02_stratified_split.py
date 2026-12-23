"""算法2：分层划分。

在项目6目录运行：
python algorithms/02_stratified_split.py --config configs/public.yaml
结果保存在 output/algorithms/02_stratified_split/summary.json。
"""

import argparse
import json
import sys
from pathlib import Path

from sklearn.model_selection import train_test_split

CASE_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(CASE_ROOT))
from src.pipeline import load_config, load_dataset


def calculate(config: dict) -> dict:
    """按配置中的总样本比例划分数据，返回各子集大小与逐类计数。"""
    frame = load_dataset(config)
    seed = int(config["random_seed"])
    test_ratio = float(config["test_size"])
    val_ratio = float(config["validation_size"])
    if not (0 < val_ratio < 1 - test_ratio < 1):
        raise ValueError("验证、测试比例均须为正且和小于1")
    # stratify 按原始标签分层，同一行的特征和标签始终一起移动。
    rest, test = train_test_split(
        frame,
        test_size=test_ratio,
        stratify=frame["fault_class"],
        random_state=seed,
    )
    # 先留出20%测试数据，验证集占余下80%的四分之一。
    relative = val_ratio / (1 - test_ratio)
    train, validation = train_test_split(
        rest, test_size=relative, stratify=rest["fault_class"], random_state=seed
    )
    parts = {"train": train, "validation": validation, "test": test}
    result = {}
    counts = {}
    seen = set()
    for key, part in parts.items():
        if seen.intersection(part.index):
            raise ValueError("不同子集出现相同行索引")
        seen.update(part.index)
        result[key] = len(part)
        counts[key] = part["fault_class"].value_counts().sort_index().to_dict()
    result["class_counts"] = counts
    return result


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
