"""钢板缺陷标签解码、不平衡处理、训练和评价。"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import ConfusionMatrixDisplay, classification_report
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

CASE_ROOT = Path(__file__).resolve().parents[1]
PROJECT_ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(PROJECT_ROOT))

from industrial_ai_utils import build_logger, load_yaml, project_path, seed_everything
from industrial_ai_utils.metrics import classification_metrics
from industrial_ai_utils.plotting import COLORS, save_figure

LABEL_COLUMNS = [
    "Pastry",
    "Z_Scratch",
    "K_Scatch",
    "Stains",
    "Dirtiness",
    "Bumps",
    "Other_Faults",
]
LABEL_NAMES = ["糕点状", "Z形划痕", "K形划痕", "污点", "脏污", "凸起", "其他缺陷"]
MODEL_DISPLAY_NAMES = {
    "logistic_regression": "逻辑回归",
    "rbf_svm": "RBF-SVM",
    "random_forest": "随机森林",
    "hist_gradient_boosting": "直方图梯度提升",
}


def load_config(path: str | Path) -> dict[str, Any]:
    """读取项目6配置。

    Args:
        path: 输入文件或配置文件路径。 类型为 ``str | Path``。

    Returns:
        完成字段校验后的项目配置字典，类型为 ``dict[str, Any]``。
    """

    return load_yaml(path, {"data_dir", "output_dir", "random_seed", "max_rows"})


def load_dataset(config: dict[str, Any]) -> pd.DataFrame:
    """读取无表头数据并用变量清单恢复字段名。

    Args:
        config: 项目配置字典，包含数据路径、算法参数和输出设置。 类型为 ``dict[str, Any]``。

    Returns:
        从文件或数据集中读取并整理后的数据，类型为 ``pd.DataFrame``。
    """

    root = project_path(config["data_dir"])
    columns = (root / "Faults27x7_var").read_text(encoding="utf-8").splitlines()
    frame = pd.read_csv(
        root / "Faults.NNA",
        sep=r"\s+",
        names=columns,
        nrows=int(config["max_rows"]),
    )
    labels = frame[LABEL_COLUMNS].to_numpy()
    if not np.isin(labels, [0, 1]).all():
        raise ValueError("独热标签只能包含0或1")
    if not np.all(labels.sum(axis=1) == 1):
        raise ValueError("每条样本必须且只能对应一种缺陷")
    frame["fault_class"] = labels.argmax(axis=1)
    return frame.drop(columns=LABEL_COLUMNS)


def random_oversample(
    features: pd.DataFrame,
    target: pd.Series,
    seed: int,
) -> tuple[pd.DataFrame, pd.Series]:
    """只在训练集内进行随机过采样，使各类达到多数类样本数。

    Args:
        features: 模型输入特征矩阵，首维为样本维。 类型为 ``pd.DataFrame``。
        target: 目标域数据、信号或文件路径。 类型为 ``pd.Series``。
        seed: 接口参数 ``seed``。 类型为 ``int``。

    Returns:
        该接口生成的结构化结果，类型为 ``tuple[pd.DataFrame, pd.Series]``。
    """

    generator = np.random.default_rng(seed)
    counts = target.value_counts()
    desired = int(counts.max())
    indices = []
    for label, count in counts.items():
        available = target.index[target == label].to_numpy()
        selected = generator.choice(available, size=desired - int(count), replace=True)
        indices.extend(available.tolist() + selected.tolist())
    generator.shuffle(indices)
    return features.loc[indices].reset_index(drop=True), target.loc[
        indices
    ].reset_index(drop=True)


def split_data(frame: pd.DataFrame, config: dict[str, Any]) -> dict[str, pd.DataFrame]:
    """按七类缺陷分层划分，过采样只在训练集之后执行。

    Args:
        frame: 待处理的表格数据。 类型为 ``pd.DataFrame``。
        config: 项目配置字典，包含数据路径、算法参数和输出设置。 类型为 ``dict[str, Any]``。

    Returns:
        无数据泄漏的数据划分结果或划分边界，类型为 ``dict[str, pd.DataFrame]``。
    """

    train_val, test = train_test_split(
        frame,
        test_size=float(config["test_size"]),
        stratify=frame["fault_class"],
        random_state=int(config["random_seed"]),
    )
    relative = float(config["validation_size"]) / (1.0 - float(config["test_size"]))
    train, validation = train_test_split(
        train_val,
        test_size=relative,
        stratify=train_val["fault_class"],
        random_state=int(config["random_seed"]),
    )
    return {"train": train, "validation": validation, "test": test}


def candidates(config: dict[str, Any]) -> dict[str, Pipeline]:
    """建立线性、核方法、集成树和梯度提升四类基线。

    Args:
        config: 项目配置字典，包含数据路径、算法参数和输出设置。 类型为 ``dict[str, Any]``。

    Returns:
        该接口生成的结构化结果，类型为 ``dict[str, Pipeline]``。
    """

    seed = int(config["random_seed"])
    return {
        "logistic_regression": Pipeline(
            [
                ("scaler", StandardScaler()),
                (
                    "model",
                    LogisticRegression(
                        max_iter=1500, class_weight="balanced", random_state=seed
                    ),
                ),
            ]
        ),
        "rbf_svm": Pipeline(
            [
                ("scaler", StandardScaler()),
                (
                    "model",
                    SVC(
                        C=float(config["svm_c"]),
                        class_weight="balanced",
                        probability=True,
                        random_state=seed,
                    ),
                ),
            ]
        ),
        "random_forest": Pipeline(
            [
                (
                    "model",
                    RandomForestClassifier(
                        n_estimators=int(config["random_forest_trees"]),
                        class_weight="balanced_subsample",
                        n_jobs=-1,
                        random_state=seed,
                    ),
                )
            ]
        ),
        "hist_gradient_boosting": Pipeline(
            [
                (
                    "model",
                    HistGradientBoostingClassifier(
                        max_iter=200, learning_rate=0.08, random_state=seed
                    ),
                )
            ]
        ),
    }


def prepare_data(config: dict[str, Any]) -> dict[str, Any]:
    """读取、划分并绘制类别分布与PCA投影。

    Args:
        config: 项目配置字典，包含数据路径、算法参数和输出设置。 类型为 ``dict[str, Any]``。

    Returns:
        完成清洗、划分或缩放后的数据及输出路径，类型为 ``dict[str, Any]``。
    """

    seed_everything(int(config["random_seed"]))
    output = project_path(config["output_dir"])
    output.mkdir(parents=True, exist_ok=True)
    frame = load_dataset(config)
    splits = split_data(frame, config)
    split_dir = output / "splits"
    split_dir.mkdir(parents=True, exist_ok=True)
    for name, part in splits.items():
        part.to_csv(split_dir / f"{name}.csv", index=False, encoding="utf-8-sig")
    figure, axis = plt.subplots(figsize=(8.5, 4.6))
    counts = (
        frame["fault_class"]
        .value_counts()
        .reindex(range(len(LABEL_NAMES)), fill_value=0)
    )
    axis.bar(LABEL_NAMES, counts, color=COLORS[0])
    axis.set(title="钢板缺陷类别分布", xlabel="缺陷类别", ylabel="样本数")
    axis.tick_params(axis="x", rotation=25)
    axis.grid(axis="y", alpha=0.2)
    save_figure(figure, output / "figures/class_distribution.png")
    features = [column for column in frame if column != "fault_class"]
    scaled = StandardScaler().fit_transform(frame[features])
    points = PCA(n_components=2, random_state=int(config["random_seed"])).fit_transform(
        scaled
    )
    figure, axis = plt.subplots(figsize=(7.5, 5.2))
    scatter = axis.scatter(
        points[:, 0], points[:, 1], c=frame["fault_class"], cmap="tab10", s=10
    )
    axis.set(title="钢板缺陷特征PCA投影", xlabel="主成分1", ylabel="主成分2")
    figure.colorbar(scatter, ax=axis, label="类别编号")
    save_figure(figure, output / "figures/pca_projection.png")
    return {"frame": frame, "splits": splits, "features": features, "output": output}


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


def evaluate_saved_model(config: dict[str, Any]) -> dict[str, Any]:
    """评价七类缺陷识别并保存混淆矩阵和逐类指标。

    Args:
        config: 项目配置字典，包含数据路径、算法参数和输出设置。 类型为 ``dict[str, Any]``。

    Returns:
        评价指标、验收状态和结果文件信息，类型为 ``dict[str, Any]``。
    """

    output = project_path(config["output_dir"])
    metadata = json.loads((output / "models/metadata.json").read_text(encoding="utf-8"))
    model = joblib.load(output / "models/best_model.joblib")
    test = pd.read_csv(output / "splits/test.csv")
    prediction = model.predict(test[metadata["features"]])
    metrics = classification_metrics(test["fault_class"].to_numpy(), prediction)
    report = classification_report(
        test["fault_class"],
        prediction,
        labels=list(range(len(LABEL_NAMES))),
        target_names=LABEL_NAMES,
        output_dict=True,
        zero_division=0,
    )
    pd.DataFrame(report).T.to_csv(
        output / "classification_report.csv", encoding="utf-8-sig"
    )
    figure, axis = plt.subplots(figsize=(7.5, 6.5))
    ConfusionMatrixDisplay.from_predictions(
        test["fault_class"],
        prediction,
        labels=list(range(len(LABEL_NAMES))),
        display_labels=LABEL_NAMES,
        cmap="Blues",
        ax=axis,
        colorbar=False,
        xticks_rotation=30,
    )
    axis.set(title="钢板缺陷测试集混淆矩阵", xlabel="预测类别", ylabel="真实类别")
    save_figure(figure, output / "figures/confusion_matrix.png")
    metrics["passed"] = bool(metrics["f1_macro"] >= 0.65)
    (output / "evaluation.json").write_text(
        json.dumps(metrics, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    return metrics
