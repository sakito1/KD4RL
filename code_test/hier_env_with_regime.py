from typing import Any, Optional

import numpy as np
import pandas as pd
import torch

from env.Hier_env import Hier_Env
from utils import config
from .ssm_regime_provider import SSMRegimeProvider


class HierEnvWithSSM(Hier_Env):
    """
    A drop-in replacement for env.Hier_env.Hier_Env that uses SSMRegimeProvider
    to drive market regime signals (per-stock bull probabilities and market score).

    It overrides the bull_matrix/bull_score initialized in the base class with
    SSM-based probabilities aligned to the environment's date index and stocks.
    """

    def __init__(
        self,
        mode: str = "train",
        dataset: Any = None,
        outer_window: int = None,
        inner_window: int = None,
        window_size: int = 60,
        start_date: str = None,
        end_date: str = None,
        initial_amount: int = None,
        transaction_cost_pct: float = None,
        cun_file: str = None,
        logger=None,
        regime_provider: Optional[SSMRegimeProvider] = None,
        bull_threshold: float = 0.5,
        agg: str = "mean",
    ):
        # Build kwargs passing only non-None to keep base defaults from config
        kwargs = dict(
            mode=mode,
            window_size=window_size,
            start_date=start_date,
            end_date=end_date,
            cun_file=cun_file,
            logger=logger,
        )
        if dataset is not None:
            kwargs["dataset"] = dataset
        if outer_window is not None:
            kwargs["outer_window"] = outer_window
        if inner_window is not None:
            kwargs["inner_window"] = inner_window
        if initial_amount is not None:
            kwargs["initial_amount"] = initial_amount
        if transaction_cost_pct is not None:
            kwargs["transaction_cost_pct"] = transaction_cost_pct

        super().__init__(**kwargs)

        self._bull_threshold = bull_threshold
        self._agg = agg
        self._provider = regime_provider or SSMRegimeProvider()

        # Build SSM-based bull matrix aligned to env timeline
        aligned_df = self._provider.get_aligned_matrix(self.all_dates, self.stocks)
        # Replace bull_score (pandas Series) and bull_matrix (torch tensor)
        self.bull_score = (
            aligned_df.mean(axis=1) if self._agg == "mean" else aligned_df.median(axis=1)
        )
        self.bull_score.name = "bull_score"
        self.bull_matrix = torch.tensor(aligned_df.to_numpy(), dtype=torch.float32, device=self.device)

    # Optionally override reset/test_reset sign computation to use threshold from ctor
    def reset(self):
        outer_prices, outer_state, inner_state, prev_weights, _sign, stocks_score = super().reset()
        # Recompute sign from SSM bull score with configured threshold
        score = self.bull_score.iloc[self.day]
        sign = 1 if score >= self._bull_threshold else -1
        return outer_prices, outer_state, inner_state, prev_weights, sign, stocks_score

    def test_reset(self):
        outer_state, inner_state, prev_weights, _sign, stocks_score = super().test_reset()
        score = self.bull_score.iloc[self.day]
        sign = 1 if score >= self._bull_threshold else -1
        return outer_state, inner_state, prev_weights, sign, stocks_score
