import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold

from Src.Core.config import RANDOM_STATE


# Chia dữ liệu Train/Test và CV folds theo registered_domain
class DomainGroupSplitter:
    def __init__(
        self,
        group_col: str = "registered_domain",
        target_col: str = "label",
        n_splits: int = 5,
        random_state: int = RANDOM_STATE,
    ) -> None:
        self.group_col = group_col
        self.target_col = target_col
        self.n_splits = n_splits
        self.random_state = random_state

    # Tách tập Train/Test không trùng domain
    def split(self, df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
        sgkf = StratifiedGroupKFold(
            n_splits=self.n_splits,
            shuffle=True,
            random_state=self.random_state,
        )
        train_idx, test_idx = next(
            sgkf.split(df, df[self.target_col], groups=df[self.group_col])
        )

        train_df = df.iloc[train_idx].reset_index(drop=True)
        test_df = df.iloc[test_idx].reset_index(drop=True)

        assert set(train_df[self.group_col]).isdisjoint(set(test_df[self.group_col]))
        return train_df, test_df

    # Trả về bộ chia CV cho quá trình tuning
    def get_cv(self, n_splits: int = 5) -> StratifiedGroupKFold:
        return StratifiedGroupKFold(
            n_splits=n_splits,
            shuffle=True,
            random_state=self.random_state,
        )
