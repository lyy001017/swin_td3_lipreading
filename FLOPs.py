import time
import torch
from thop import profile

# ===============================
# 1. 导入你已有的函数
# ===============================
from main_mps import get_model_from_json, args
from main_mps import  device
# ===============================
# 2. 参数量统计
# ===============================
def count_params(model):
    """
    返回模型参数量（单位：Million）
    """
    return sum(p.numel() for p in model.parameters()) / 1e6


# ===============================
# 3. FLOPs 统计
# ===============================
def count_flops(model, T=29, H=88, W=88):
    """
    使用 thop 统计 FLOPs
    """
    model.eval()

    # LRW 标准输入
    dummy_input = torch.randn(1, 1, T, H, W).to(device)
    lengths = torch.tensor([T]).to(device)

    flops, params = profile(
        model,
        inputs=(dummy_input, lengths),
        verbose=False
    )

    return flops / 1e9  # G FLOPs


# ===============================
# 4. FPS 测试
# ===============================
def measure_fps(model, T=29, H=96, W=96, repeat=100):
    """
    测量推理 FPS（batch=1）
    """
    model.eval()

    dummy_input = torch.randn(1, 1, T, H, W).to(device)
    lengths = torch.tensor([T]).to(device)

    # warm-up
    with torch.no_grad():
        for _ in range(10):
            _ = model(dummy_input, lengths)

    if device.type == 'cuda':
        torch.cuda.synchronize()

    start = time.time()
    with torch.no_grad():
        for _ in range(repeat):
            _ = model(dummy_input, lengths)

    if device.type == 'cuda':
        torch.cuda.synchronize()

    elapsed = time.time() - start
    fps = repeat / elapsed
    return fps


# ===============================
# 5. 主函数
# ===============================
def main():
    print("\n========== Model Complexity Evaluation ==========\n")

    # ⚠️ 使用你已有的 JSON 配置
    print(f"Using config: {args.config_path}")

    # 1️⃣ 加载模型（你现在的方式）
    model = get_model_from_json()
    model = model.to(device)

    # 2️⃣ Params
    params_m = count_params(model)

    # 3️⃣ FLOPs
    flops_g = count_flops(model)

    # 4️⃣ FPS
    fps = measure_fps(model)

    # 5️⃣ 输出结果（论文级）
    print("\n========== Results ==========")
    print(f"Params (M): {params_m:.2f}")
    print(f"FLOPs (G):  {flops_g:.2f}")
    print(f"FPS:        {fps:.2f}")
    print("================================\n")


if __name__ == "__main__":
    main()