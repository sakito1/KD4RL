import torch

print('CUDA版本:', torch.version.cuda)
print('GPU是否可用:', torch.cuda.is_available())
print('GPU数量:', torch.cuda.device_count())
print('当前GPU名称:', torch.cuda.get_device_name(0))