from abc import ABC, abstractmethod
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import RandomizedSearchCV, cross_val_predict

from Src.Core.config import RANDOM_STATE


# Lớp cơ sở chung cho các mô hình phân loại URL Phishing
class BasePhishingModel(ABC):
    def __init__(self, estimator: Any, threshold: float = 0.5) -> None:
        self.estimator = estimator
        self.threshold = threshold

    # Không gian siêu tham số mặc định của từng mô hình
    @abstractmethod
    def default_param_grid(self) -> dict[str, list[Any]]:
        pass

    # Huấn luyện mô hình trên tập dữ liệu đầu vào
    def fit(self, X: pd.DataFrame | np.ndarray, y: pd.Series | np.ndarray) -> "BasePhishingModel":
        self.estimator.fit(X, y)
        return self

    # Trả về xác suất dự đoán thuộc lớp Phishing (nhãn 1)
    def predict_proba(self, X: pd.DataFrame | np.ndarray) -> np.ndarray:
        return self.estimator.predict_proba(X)[:, 1]

    # Dự đoán nhãn 0/1 dựa trên ngưỡng self.threshold
    def predict(self, X: pd.DataFrame | np.ndarray) -> np.ndarray:
        return (self.predict_proba(X) >= self.threshold).astype(int)

    # Tìm bộ siêu tham số tối ưu bằng RandomizedSearchCV chấm điểm ROC-AUC
    def tune(
        self,
        X: pd.DataFrame | np.ndarray,
        y: pd.Series | np.ndarray,
        groups: pd.Series | np.ndarray,
        cv: Any,
        n_iter: int = 15,
        param_distributions: dict[str, list[Any]] | None = None,
    ) -> tuple[dict[str, Any], float, pd.DataFrame]:
        params = param_distributions or self.default_param_grid()
        search = RandomizedSearchCV(
            estimator=self.estimator,
            param_distributions=params,
            n_iter=n_iter,
            scoring="roc_auc",
            cv=cv,
            random_state=RANDOM_STATE,
            n_jobs=1,
            verbose=1,
        )
        search.fit(X, y, groups=groups)
        self.estimator = search.best_estimator_
        return search.best_params_, float(search.best_score_), pd.DataFrame(search.cv_results_)

    # Trượt ngưỡng trên xác suất Out-of-Fold để tìm ngưỡng có F1-score cao nhất
    def find_best_threshold(
        self,
        X: pd.DataFrame | np.ndarray,
        y: pd.Series | np.ndarray,
        groups: pd.Series | np.ndarray,
        cv: Any,
    ) -> tuple[float, float, np.ndarray]:
        oof_probs = cross_val_predict(
            self.estimator,
            X,
            y,
            groups=groups,
            cv=cv,
            method="predict_proba",
            n_jobs=1,
        )[:, 1]

        thresholds = np.arange(0.10, 0.91, 0.01)
        f1_scores = [f1_score(y, oof_probs >= t, zero_division=0) for t in thresholds]
        best_idx = int(np.argmax(f1_scores))

        self.threshold = float(thresholds[best_idx])
        return self.threshold, float(f1_scores[best_idx]), oof_probs

    # Đánh giá các chỉ số phân loại trên tập dữ liệu kiểm thử
    def evaluate(self, X: pd.DataFrame | np.ndarray, y: pd.Series | np.ndarray) -> dict[str, float]:
        y_prob = self.predict_proba(X)
        y_pred = (y_prob >= self.threshold).astype(int)
        return {
            "accuracy": float(accuracy_score(y, y_pred)),
            "precision": float(precision_score(y, y_pred, zero_division=0)),
            "recall": float(recall_score(y, y_pred, zero_division=0)),
            "f1": float(f1_score(y, y_pred, zero_division=0)),
            "roc_auc": float(roc_auc_score(y, y_prob)),
            "threshold": float(self.threshold),
        }

    # Lưu mô hình và ngưỡng tối ưu ra tệp
    def save(self, filepath: Path) -> None:
        filepath.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump({"estimator": self.estimator, "threshold": self.threshold}, filepath)

    # Nạp mô hình và ngưỡng đã lưu từ tệp
    @classmethod
    def load(cls, filepath: Path) -> "BasePhishingModel":
        payload = joblib.load(filepath)
        instance = cls.__new__(cls)
        instance.estimator = payload["estimator"]
        instance.threshold = payload["threshold"]
        return instance
