"""
Example: use SSM-driven regime in hierarchical training without modifying core files.

Two options shown:
  1) Instantiate env directly with HierEnvWithSSM and plug into your agent/trainer.
  2) Monkey-patch env.Hier_env.Hier_Env to our subclass so Train.HierTrain uses it.
"""

from utils.Log import create_logger
from Train.HierTrain import HierTrading

from code_test.ssm_regime_provider import SSMRegimeProvider
from code_test.hier_env_with_regime import HierEnvWithSSM


def run_with_custom_env():
    cun_path = 'checkpoints/nas100'
    logger = create_logger(cun_path)
    trainer = HierTrading(cun_path, logger)

    # Replace env factory to use SSM regime
    def create_env_with_ssm(mode, start_date, end_date):
        return HierEnvWithSSM(
            mode=mode,
            start_date=start_date,
            end_date=end_date,
            cun_file=f"{trainer.dir_path}",
            logger=logger,
            regime_provider=SSMRegimeProvider(
                model_path='ssm_single_online_outputs/best_single.pth',
                K=2,
            ),
            bull_threshold=0.5,
            agg='mean',
        )

    # Monkey-patch trainer.create_env
    trainer.create_env = create_env_with_ssm  # type: ignore

    # Train or test as usual
    trainer.run_test()


if __name__ == '__main__':
    run_with_custom_env()
