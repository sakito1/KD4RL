from utils.Log import create_logger
from Train.baseline import baseline
from Train.HierTrain import Hier_RL
from AlphaStock.Train import Alpha_stock
from Train.InnerTraining import Inner_RL
from Train.OuterTraining import Outer_rl
from Train.OuterTraining_seg import Outer_rl_seg
from Train.InnerTraining import Inner_RL
from Create_GMM_para import GMM_pipeline
if __name__ == '__main__':
    cun_path = 'checkpoints/nas100'
    logger = create_logger(cun_path)
    # baseline(cun_path,logger) # 在线模型
    # Alpha_stock(cun_path, logger)
    # Hier_RL(cun_path, logger)
    # InnerRL(cun_path, logger)
    # GMM_pipeline(cun_path) # 训练SSM模型，并生成对应嵌入和参数
    # Outer_rl_seg(cun_path,logger)
    Outer_rl(cun_path,logger)
    # Inner_RL(cun_path, logger)


