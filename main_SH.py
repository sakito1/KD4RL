from utils.Log import create_logger
from Train.baseline import baseline
from Train.HierTrain import Hier_RL
from AlphaStock.Train import Alpha_stock
from Train.InnerTraining import Inner_RL
from Train.OuterTraining import Outer_rl
from Train.OuterTraining_seg import Outer_rl_seg
from Train.InnerTraining import Inner_RL
from SSM_pipeline import full_pipeline
from Train.OuterTraining_alpha import Outer_train_alpha
if __name__ == '__main__':
    cun_path = 'checkpoints/CN_wind_复权'
    logger = create_logger(cun_path)
    # baseline(cun_path,logger) # 在线模型
    # Alpha_stock(cun_path, logger) # alphastock
    # SSM model训练
    # full_pipeline(cun_path, logger, K=2, horizon=1, do_train=True)  # 训练SSM模型，并生成对应嵌入和参数
    # Outer_rl_seg(cun_path,logger) # 外层训练代码
    Outer_rl(cun_path,logger)
    # Inner_RL(cun_path, logger)






