"""算法8：候选模型比较。

本文件直接展开核心计算，公共模块仅提供数据读取、网络类和绘图工具。
运行示例：python algorithms/08_model_comparison.py --config configs/smoke.yaml

本文件直接展开核心计算，公共模块仅提供数据读取、网络类和绘图工具。
运行示例：python algorithms/08_model_comparison.py --config configs/smoke.yaml

本文件直接展开核心计算，公共模块仅提供数据读取、网络类和绘图工具。
运行示例：python algorithms/08_model_comparison.py --config configs/smoke.yaml

本文件直接展开核心计算，公共模块仅提供数据读取、网络类和绘图工具。
运行示例：python algorithms/08_model_comparison.py --config configs/smoke.yaml
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import joblib
import matplotlib.pyplot as plt

CASE_ROOT = Path(__file__).resolve().parents[1]
PROJECT_ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(CASE_ROOT))
sys.path.insert(0, str(PROJECT_ROOT))

from src.pipeline import (
    COLORS,
    MODEL_DISPLAY_NAMES,
    build_logger,
    candidates,
    classification_metrics,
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


def train_models(config: dict[str, Any]) -> dict[str, Any]:
    """训练四种模型并依据验证集宏平均F1选择最佳模型。

    Args:
        config: 项目配置字典，包含数据路径、算法参数和输出设置。 类型为 ``dict[str, Any]``。

    Returns:
        训练历史、最佳指标和检查点路径等训练元数据，类型为 ``dict[str, Any]``。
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
        model.fit(x_train, y_train)
        prediction = model.predict(validation[features])
        metrics = classification_metrics(
            validation["fault_class"].to_numpy(), prediction
        )
        results[name] = metrics
        joblib.dump(model, model_dir / f"{name}.joblib")
        if metrics["f1_macro"] > best_score:
            best_name, best_score = name, metrics["f1_macro"]
    joblib.dump(
        joblib.load(model_dir / f"{best_name}.joblib"), model_dir / "best_model.joblib"
    )
    metadata = {
        "best_model": best_name,
        "validation_metrics": results,
        "features": features,
    }
    (model_dir / "metadata.json").write_text(
        json.dumps(metadata, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    figure, axis = plt.subplots(figsize=(8, 4.5))
    axis.bar(
        [MODEL_DISPLAY_NAMES.get(name, name) for name in results],
        [value["f1_macro"] for value in results.values()],
        color=COLORS[:4],
    )
    axis.set(
        title="候选模型宏平均F1比较", xlabel="模型", ylabel="宏平均F1", ylim=(0, 1)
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
        default=CASE_ROOT / "configs/smoke.yaml",
        help="YAML配置文件路径",
    )
    config = load_config(parser.parse_args().config)
    result = train_models(config)
    if hasattr(result, "to_dict"):
        result = result.to_dict(orient="records")
    save_summary("08_model_comparison", result)


if __name__ == "__main__":
    main()
