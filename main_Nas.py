from utils.Log import create_logger
from Train.baseline import baseline
from Train.BaseTrain import Base_RL
from Train.HierTrain import Hier_RL
from AlphaStock.Train import Alpha_stock
from Train.InnerTraining import Inner_RL



if __name__ == '__main__':
    cun_path = 'checkpoints/nas100'
    logger = create_logger(cun_path)
    # baseline(cun_path,logger) # 在线模型
    # Alpha_stock(cun_path, logger)
    # Hier_RL(cun_path, logger)
    Inner_RL(cun_path, logger)







