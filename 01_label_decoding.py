"""算法1：七类独热标签解码。

在项目6目录运行：
python algorithms/01_label_decoding.py --config configs/public.yaml
结果保存在 output/algorithms/01_label_decoding/summary.json。
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

CASE_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(CASE_ROOT))
from src.pipeline import LABEL_COLUMNS, LABEL_NAMES, load_config, project_path


def decode_labels(frame: pd.DataFrame) -> pd.Series:
    """将 N 行原始记录中的七列独热标签转换为长度为 N 的类别编号。

    frame 必须包含 LABEL_COLUMNS 中的全部字段，列名沿用 UCI 数据。
    返回值保留原行索引，取值为 0 至 6。无效标签引发 ValueError。
    例如 [0, 1, 0, 0, 0, 0, 0] 表示编号 1，即 Z 形划痕。
    """
    # 指定列顺序，避免输入表的列位置变化导致类别编号错位。
    labels = frame.loc[:, LABEL_COLUMNS].to_numpy()
    if len(labels) == 0:
        raise ValueError("没有可解码的记录")
    # 仅检查行和会漏掉 [2, -1, 0, ...]，因此先检查元素再检查行和。
    binary = np.isin(labels, [0, 1]).all(axis=1)
    single = np.count_nonzero(labels == 1, axis=1) == 1
    bad = np.flatnonzero(~(binary & single))
    if bad.size:
        raise ValueError(f"第 {bad[0] + 1} 条记录的七个标签应为一个1和六个0")
    # axis=1 沿每一行查找唯一的 1，返回从零开始的列位置。
    ids = np.argmax(labels, axis=1)
    return pd.Series(ids, index=frame.index, name="fault_class")


def calculate(config: dict) -> dict:
    """读取 data_dir 下至多 max_rows 行记录，返回中文类别名和样本数。"""
    folder = project_path(config["data_dir"])
    fields = folder / "Faults27x7_var"
    columns = fields.read_text(encoding="utf-8").splitlines()
    # Faults.NNA 没有表头。先读取 27 个特征和 7 个标签，再补列名。
    frame = pd.read_csv(
        folder / "Faults.NNA",
        sep=r"\s+",
        header=None,
        nrows=int(config["max_rows"]),
    )
    if frame.shape[1] != 34 or len(columns) != 34:
        raise ValueError("钢板数据和字段清单均须包含34列")
    frame.columns = columns
    ids = decode_labels(frame)
    # minlength 保证某一类缺席时也会报告零，便于识别缺类问题。
    counts = np.bincount(ids, minlength=len(LABEL_NAMES))
    result = {}
    for index, name in enumerate(LABEL_NAMES):
        result[name] = int(counts[index])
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
