"""算法8：比较四个模型的验证集表现，按宏平均 F1 选择模型。

在项目6目录运行：
python algorithms/08_model_comparison.py --config configs/public.yaml
数据划分、补样和模型构造分别对应算法2、4和7。
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import joblib
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import confusion_matrix

CASE_ROOT = Path(__file__).resolve().parents[1]
PROJECT_ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(CASE_ROOT))
sys.path.insert(0, str(PROJECT_ROOT))

from src.pipeline import (
    COLORS,
    MODEL_DISPLAY_NAMES,
    build_logger,
    candidates,
    load_config,
    prepare_data,
    random_oversample,
    save_figure,
)


def save_summary(name: str, payload: object) -> None:
    """将算法参数、指标和文件路径保存为UTF-8 JSON。

    Args:
        name: 当前算法编号和名称。
        payload: 可被JSON序列化的结果对象。

    Returns:
        无返回值；结果写入 ``output/algorithms/<name>/summary.json``。
    """

    output = CASE_ROOT / "output/algorithms" / name
    output.mkdir(parents=True, exist_ok=True)
    text = json.dumps(
        payload,
        ensure_ascii=False,
        indent=2,
        default=str,
    )
    (output / "summary.json").write_text(text + "\n", encoding="utf-8")
    print(text)


def score(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    """输入等长的一维真实、预测编号，返回五项指标。类别编号为0至6。"""
    # 行是真实类别，列是预测类别。对角线记录各类正确预测数。
    cm = confusion_matrix(y_true, y_pred, labels=np.arange(7))
    correct = cm.diagonal()
    actual = cm.sum(axis=1)
    predicted = cm.sum(axis=0)
    if np.any(actual == 0):
        raise ValueError("七类验证集必须包含每一类样本")
    # 未预测到某一类时，其精确率取0。
    precision = correct / np.maximum(predicted, 1)
    recall = correct / actual
    # 先逐类计算 F1，再取算术平均。漏检与误报均进入分母。
    f1 = 2 * correct / (actual + predicted)
    return {
        "accuracy": float(correct.sum() / cm.sum()),
        "balanced_accuracy": float(recall.mean()),
        "precision_macro": float(precision.mean()),
        "recall_macro": float(recall.mean()),
        "f1_macro": float(f1.mean()),
    }


def train_models(config: dict[str, Any]) -> dict[str, Any]:
    """按配置训练候选模型，返回最佳名称、验证指标和特征列。

    训练集用于拟合，验证集用于选模。测试集留给 evaluate.py。
    """
    prepared = prepare_data(config)
    train = prepared["splits"]["train"]
    validation = prepared["splits"]["validation"]
    features = prepared["features"]
    x_train, y_train = random_oversample(
        train[features], train["fault_class"], int(config["random_seed"])
    )
    output = prepared["output"]
    logger = build_logger(config["case_name"], output / "logs/train.log")
    model_dir = output / "models"
    model_dir.mkdir(parents=True, exist_ok=True)
    results = {}
    best_name = ""
    best_score = -1.0
    for name, model in candidates(config).items():
        logger.info("训练模型: %s", name)
        # 仅对训练集进行拟合，预测时沿用已拟合的流水线。
        model.fit(x_train, y_train)
        prediction = model.predict(validation[features])
        metrics = score(validation["fault_class"].to_numpy(), prediction)
        results[name] = metrics
        joblib.dump(model, model_dir / f"{name}.joblib")
        # 同分时保留先出现的候选模型。
        if metrics["f1_macro"] > best_score:
            best_name, best_score = name, metrics["f1_macro"]
    joblib.dump(
        joblib.load(model_dir / f"{best_name}.joblib"),
        model_dir / "best_model.joblib",
    )
    metadata = {
        "best_model": best_name,
        "validation_metrics": results,
        "features": features,
    }
    (model_dir / "metadata.json").write_text(
        json.dumps(metadata, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    figure, axis = plt.subplots(figsize=(8, 4.5))
    axis.bar(
        [MODEL_DISPLAY_NAMES.get(name, name) for name in results],
        [value["f1_macro"] for value in results.values()],
        color=COLORS[:4],
    )
    axis.set(
        title="候选模型宏平均F1比较",
        xlabel="模型",
        ylabel="宏平均F1",
        ylim=(0, 1),
    )
    axis.tick_params(axis="x", rotation=15)
    axis.grid(axis="y", alpha=0.2)
    save_figure(figure, output / "figures/model_comparison.png")
    return metadata


def main() -> None:
    """读取配置，执行展开后的核心算法并保存结果。"""

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--config",
        type=Path,
        default=CASE_ROOT / "configs/public.yaml",
        help="YAML配置文件路径",
    )
    config = load_config(parser.parse_args().config)
    result = train_models(config)

    save_summary("08_model_comparison", result)


if __name__ == "__main__":
    main()
