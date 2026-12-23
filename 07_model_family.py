"""算法7：候选模型构造。

在项目6目录运行：
python algorithms/07_model_family.py --config configs/public.yaml
结果保存在 output/algorithms/07_model_family/summary.json。
"""

import argparse
import json
import sys
from pathlib import Path

from sklearn.ensemble import (
    HistGradientBoostingClassifier,
    RandomForestClassifier,
)
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

CASE_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(CASE_ROOT))
from src.pipeline import load_config


def build_models(config: dict) -> dict[str, Pipeline]:
    """读取种子、SVM惩罚系数和森林树数，返回四条未拟合的分类流水线。

    各流水线接受形状为 (N, 27) 的特征和长度为 N 的类别编号。
    用法：models = build_models(config)，再选择一个模型调用 fit(X, y)。
    """
    seed = int(config["random_seed"])
    # 线性得分经 Softmax 转换为类别概率。限制最大迭代次数。
    lr = LogisticRegression(
        max_iter=1500, class_weight="balanced", random_state=seed
    )
    # C 越大，对训练误差的惩罚越强。RBF 核依赖样本间距离。
    svm = SVC(
        kernel="rbf",
        C=float(config["svm_c"]),
        class_weight="balanced",
        probability=True,
        random_state=seed,
    )
    # 各树按各自的自助样本频数计算权重，预测时平均各树的类别概率。
    forest = RandomForestClassifier(
        n_estimators=int(config["random_forest_trees"]),
        class_weight="balanced_subsample",
        n_jobs=-1,
        random_state=seed,
    )
    # 每轮用新树修正已有预测，学习率控制每轮修正幅度。
    boost = HistGradientBoostingClassifier(
        max_iter=200, learning_rate=0.08, random_state=seed
    )
    # 两个尺度敏感的模型分别持有自己的缩放器；树模型直接使用原始尺度。
    return {
        "logistic_regression": Pipeline(
            [("scaler", StandardScaler()), ("model", lr)]
        ),
        "rbf_svm": Pipeline([("scaler", StandardScaler()), ("model", svm)]),
        "random_forest": Pipeline([("model", forest)]),
        "hist_gradient_boosting": Pipeline([("model", boost)]),
    }


def calculate(config: dict) -> dict:
    """构造四个分类器，返回模型名称、处理顺序与关键超参数。"""
    models = build_models(config)
    settings = {}
    for name, pipeline in models.items():
        model = pipeline.named_steps["model"]
        params = model.get_params()
        keys = [
            "C",
            "kernel",
            "class_weight",
            "n_estimators",
            "max_iter",
            "learning_rate",
        ]
        settings[name] = {
            "steps": list(pipeline.named_steps),
            "parameters": {key: params[key] for key in keys if key in params},
        }
    return {"models": list(models), "settings": settings}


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
