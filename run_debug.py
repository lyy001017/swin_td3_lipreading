import torch
from lipreading.dataset import MyDataset, pad_packed_collate
from lipreading.utils import read_txt_lines
import  numpy  as np


# 模拟参数配置
class Args:
    modality = 'video'
    data_dir = 'data'
    annonation_direc = 'LRW_skeleton'
    label_path = 'labels/500WordsSortedList.txt'
    use_boundary = False


args = Args()


# 1. 定义简单的预处理（只做基本的，看看原始数值）
# 注意：这里模拟 dataset.py 里的逻辑，看看出来的数据是多少
def debug_preprocessing(x):
    # 模拟 Normalize(0, 255)
    x = x.astype(np.float32) / 255.0
    return torch.from_numpy(x).permute(3, 0, 1, 2)  # (T, H, W, C) -> (C, T, H, W) 或类似


# 2. 加载数据集
ds = MyDataset(
    modality=args.modality,
    data_partition='train',
    data_dir=args.data_dir,
    label_fp=args.label_path,
    annonation_direc=args.annonation_direc,
    preprocessing_func=None,  # 先不传复杂预处理，我们手动看 raw data
    data_suffix='.npz',
    use_boundary=args.use_boundary
)

print(f"Dataset length: {len(ds)}")

# 3. 取一个样本看看
item, label = ds[0]  # 这里调用 __getitem__
# item 是 raw numpy array

print(f"\n--- Data Check ---")
print(f"Shape: {item.shape}")
print(f"Type: {item.dtype}")
print(f"Min value: {item.min()}")
print(f"Max value: {item.max()}")
print(f"Mean value: {item.mean()}")

if item.max() > 1.0:
    print("⚠️ 警告：原始数据包含大于 1.0 的值 (0-255?)")
else:
    print("✅ 原始数据似乎是 0-1 范围")

# 4. 检查标签
print(f"\n--- Label Check ---")
print(f"Label index: {label}")
# 看看 label index 是否在 0-499 之间
if 0 <= label < 500:
    print("✅ 标签范围正常")
else:
    print("⚠️ 警告：标签越界")