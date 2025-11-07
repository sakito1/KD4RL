SSM Regime Integration

What this adds
- `code_test/ssm_regime_provider.py`: Loads your trained Switching SSM (from `test.py` family),
  performs online inference per stock, and produces per-date P(bull) per stock plus an aggregated market score.
- `code_test/hier_env_with_regime.py`: Subclass of `env.Hier_env.Hier_Env` that replaces the built-in
  bull/bear signal with the SSM-based probabilities. The rest of your pipeline (agent, trainers) stays unchanged.
- `code_test/integration_example.py`: Example showing how to run testing with the SSM-driven env without touching core files.

Quick start
1) Ensure your trained SSM weights exist (default: `ssm_single_online_outputs/best_single.pth`).
2) Use the SSM env in your trainer by overriding the env factory, e.g.:

   from code_test.ssm_regime_provider import SSMRegimeProvider
   from code_test.hier_env_with_regime import HierEnvWithSSM

   provider = SSMRegimeProvider(model_path='ssm_single_online_outputs/best_single.pth', K=2)
   env = HierEnvWithSSM(mode='test', start_date=None, end_date=None, cun_file='checkpoints/nas100', logger=logger, regime_provider=provider, bull_threshold=0.5, agg='mean')

   # Or, see `code_test/integration_example.py` for a trainer integration.

Notes
- The provider normalizes features causally and infers regimes online, then computes bull/bear mapping
  using Sharpe-like score on the training window (from `utils.config`). It uses P(bull) as the signal.
- The env’s `sign` is computed by thresholding the aggregated market score; per-stock P(bull) drives
  `stocks_score` for outer action selection.

Where else to apply the regime module
- Replay sampling: maintain separate buffers for bull/bear and sample proportionally to current regime.
- Regime-conditioned objectives: upweight volatility/turnover penalties in bear; emphasize raw return in bull.
- Risk budgets: tighten max position/weight bounds in bear; relax in bull. Adjust entropy/temperature per regime.
- Outer/inner coordination: schedule inner updates less aggressively when regime confidence is low.
- Validation & reporting: compute per-regime performance metrics (return, Sharpe, drawdown) for clearer diagnostics.

