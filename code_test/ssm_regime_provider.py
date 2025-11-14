import os
import math
from typing import Dict, List, Tuple, Optional

import numpy as np
import pandas as pd
import torch

# Reuse your SSM utilities from SSM_model.py
from SSM_model import (
    SwitchingSSM,
    causal_rolling_normalize,
    infer_online_gamma_asset,
    compute_regime_ret_stats,
    pick_bull_bear_from_stats,
)

try:
    import utils.config as config
except Exception as e:
    raise RuntimeError(f"Failed to import utils.config: {e}")


class SSMRegimeProvider:
    """
    Loads a trained SSM model and provides per-stock, per-date bull probabilities
    and aggregated market regime scores for use by hierarchical RL.

    Workflow per stock:
      1) Load CSV features from config.dataset['data_path'] / f"{symbol}.csv".
      2) Normalize causally via causal_rolling_normalize (no leakage).
      3) Do online inference over full period to get gamma_t (T x K).
      4) Determine bull/bear mapping by Sharpe-like score on TRAIN period.
      5) P(bull)_t = gamma_t[:, bull_id].
    """

    def __init__(
        self,
        model_path: str = "ssm_single_online_outputs/best_single.pth",
        K: int = 2,
        device: Optional[torch.device] = None,
    ) -> None:
        self.model_path = model_path
        self.K = K
        self.device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self._model: Optional[SwitchingSSM] = None

        self._bull_prob_df: Optional[pd.DataFrame] = None  # index: dates, columns: symbols
        self._symbols: Optional[List[str]] = None

    # -------- Public API --------
    def load(self) -> None:
        if self._model is not None:
            return
        feature_names = config.dataset["features_name"]
        x_dim = len(feature_names)
        # Build model skeleton compatible with saved weights
        m = SwitchingSSM(x_dim=x_dim, h_dim=32, K=self.K, num_assets=1, asset_emb_dim=4, kappa_sticky=2.0)
        state = torch.load(self.model_path, map_location=self.device)
        if "model_state" in state:
            state = state["model_state"]
        m.load_state_dict(state, strict=False)
        m.to(self.device)
        m.eval()
        self._model = m

    def build_stock_bull_matrix(self, symbols: List[str]) -> pd.DataFrame:
        """Return DataFrame[date x symbol] with P(bull) in [0,1]."""
        self.load()
        assert self._model is not None
        feature_names = config.dataset["features_name"]

        data_dir = config.dataset["data_path"]
        # Collect per-stock series
        series_dict: Dict[str, pd.Series] = {}
        union_index: Optional[pd.DatetimeIndex] = None

        for sym in symbols:
            csv_path = os.path.join(data_dir, f"{sym}.csv")
            if not os.path.exists(csv_path):
                raise FileNotFoundError(f"CSV not found for symbol {sym}: {csv_path}")

            df = pd.read_csv(csv_path, parse_dates=["Date"], index_col="Date").sort_index()
            # Keep full train+test window from config
            df = df[(df.index >= config.train_start_date) & (df.index <= config.test_end_date)]

            X_all, y_all, idx_all = causal_rolling_normalize(df, feature_names, window=config.outer_window)

            # Online inference over full window
            gamma_full, _, _, _ = infer_online_gamma_asset(
                self._model,
                X_all,
                y_all,
                asset_id=0,
                device=self.device,
                bull_bear=None,
                return_mu_sigma=True,
            )

            # Determine bull/bear using TRAIN period only
            mask_tr = (idx_all >= config.train_start_date) & (idx_all <= config.train_end_date)
            stats = compute_regime_ret_stats(y_all[mask_tr], gamma_full[mask_tr])
            bull_id, bear_id, *_ = pick_bull_bear_from_stats(stats)

            p_bull = gamma_full[:, bull_id]  # (T,)
            ser = pd.Series(p_bull, index=idx_all, name=sym)
            series_dict[sym] = ser
            union_index = ser.index if union_index is None else union_index.union(ser.index)

        # Align into a DataFrame and forward-fill minor gaps per symbol
        all_syms = list(series_dict.keys())
        mat = []
        for sym in all_syms:
            s = series_dict[sym].reindex(union_index).ffill().bfill()
            mat.append(s)
        bull_df = pd.concat(mat, axis=1)
        bull_df.columns = all_syms

        self._bull_prob_df = bull_df
        self._symbols = all_syms
        return bull_df

    def get_market_score(self, agg: str = "mean") -> pd.Series:
        """Aggregate per-stock P(bull) to market score per date."""
        if self._bull_prob_df is None:
            raise RuntimeError("Call build_stock_bull_matrix(symbols) first")
        if agg == "mean":
            return self._bull_prob_df.mean(axis=1)
        elif agg == "median":
            return self._bull_prob_df.median(axis=1)
        else:
            raise ValueError(f"Unsupported agg: {agg}")

    def get_aligned_matrix(self, dates: List[pd.Timestamp], symbols: List[str]) -> pd.DataFrame:
        """Return P(bull) matrix aligned to given dates and symbols."""
        if self._bull_prob_df is None:
            self.build_stock_bull_matrix(symbols)
        assert self._bull_prob_df is not None
        # Ensure all requested symbols exist
        missing = [s for s in symbols if s not in self._bull_prob_df.columns]
        if missing:
            # Build for missing only and merge
            self.build_stock_bull_matrix(symbols)
        df = self._bull_prob_df.reindex(dates).ffill().bfill()
        return df[symbols]


__all__ = ["SSMRegimeProvider"]

