import torch
from lipreading.model import Lipreading
from main import get_model_from_json, visualize_feature_maps

# 1. 加载 args（和训练时一样），并构建模型
from main import args, get_model_from_json  # 这里直接复用 main.py 里的 args

model = get_model_from_json()
# 加载你训练好的最好模型
state = torch.load('/path/to/best_model.pth', map_location='cuda')
model.load_state_dict(state['model_state_dict'])
model.cuda()
model.eval()

# 2. 选择要 hook 的层（示例，具体看你模型结构）
layer = model.frontend3D[0]    # 或者 model.backbone.layer4[-1].conv2 等

# 3. 调用可视化函数
mouth_npz = '/path/to/some_sequence.npz'  # 内部要求与 extract_feats 同样格式：{'data': TxHxW}
save_dir = './vis_example'

visualize_feature_maps(model, mouth_npz, save_dir, target_layer=layer, max_frames=10)