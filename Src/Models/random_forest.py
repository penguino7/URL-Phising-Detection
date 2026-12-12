from typing import Any

import pandas as pd
from sklearn.ensemble import RandomForestClassifier

from Src.Core.config import N_JOBS, RANDOM_STATE
from Src.Models.base import BasePhishingModel


# Mô hình Random Forest phát hiện URL Phishing
class RandomForestPhishingModel(BasePhishingModel):
    def __init__(self, threshold: float = 0.5, **kwargs: Any) -> None:
        params = {"random_state": RANDOM_STATE, "n_jobs": N_JOBS, **kwargs}
        super().__init__(estimator=RandomForestClassifier(**params), threshold=threshold)

    # Không gian siêu tham số mặc định cho quá trình tuning Random Forest
    def default_param_grid(self) -> dict[str, list[Any]]:
        return {
            "n_estimators": [100, 150, 200, 250, 300],
            "max_depth": [15, 20, 25, 30, 35, None],
            "min_samples_split": [2, 5, 10, 15],
            "min_samples_leaf": list(range(1, 11)),
            "max_features": ["sqrt", "log2", 0.3, 0.5],
        }

    # Trả về bảng xếp hạng độ quan trọng của các đặc trưng
    def get_feature_importance(self, feature_names: list[str]) -> pd.DataFrame:
        return (
            pd.DataFrame({
                "feature": feature_names,
                "importance": self.estimator.feature_importances_,
            })
            .sort_values("importance", ascending=False)
            .reset_index(drop=True)
        )
