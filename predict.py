#!/usr/bin/env python3
# visualize_prediction.py
# 用法示例：
# python visualize_prediction.py --video example.mp4 --config-path configs/lrw_resnet18_tcn.json --ckpt path/to/model.pth --labels labels/500WordsSortedList.txt --out out_vis.mp4

import os
import sys
import argparse
import time
from typing import List, Tuple

import cv2
import numpy as np
import torch
import torch.nn.functional as F

# 尝试导入项目的主入口以获取 get_model_from_json
# 假设 main.py 在项目根
try:
    from main import get_model_from_json
except Exception as e:
    get_model_from_json = None
    print("警告：无法直接 import get_model_from_json():", e)

# 若你在项目中实现了 ctс decoder 类，这里我们也支持直接贪心解码
# 但脚本并不依赖特定decoder类；它期待模型前向返回两种形式之一：
# 1) classification logits: Tensor (B, num_classes)
# 2) (cls_logits, (ctc_logits, ctc_log_probs, ctc_lengths))
#
# 如果你已经把 CTCAttentionDecoder 之类加入 model 并返回 tuple，本脚本会贪心解码 ctc_log_probs。
#
# 如果你想强制使用项目内裁嘴脚本，请把下面的路径替换为你本地裁嘴脚本路径。
# 开发者上传的裁嘴脚本示例路径（在我们的会话历史里）：
PROJECT_CROP_SCRIPT = "/mnt/data/crop_mouth_from_video.py"  # <-- 如果你希望以脚本形式调用，请修改或留空

# ----------------------------
# 常用工具
# ----------------------------
def load_labels(labels_txt: str) -> List[str]:
    """读取 LRW 的 500 个单词标签，一行为一个单词，返回索引->词"""
    with open(labels_txt, 'r', encoding='utf-8') as f:
        labels = [line.strip() for line in f if line.strip() != '']
    return labels

def greedy_ctc_decode_from_log_probs(log_probs: torch.Tensor, lengths: List[int], idx2char: dict = None, blank: int = 0) -> List[str]:
    """
    log_probs: (B, T, V) - log softmax already
    lengths: list of valid lengths
    idx2char: optional mapping idx->char (if None, return idx list as string)
    """
    probs = log_probs.exp()
    argmax = torch.argmax(probs, dim=-1).cpu().numpy()  # (B, T)
    results = []
    for i in range(argmax.shape[0]):
        L = lengths[i]
        seq = argmax[i, :L].tolist()
        prev = None
        chars = []
        for s in seq:
            if s == prev:
                prev = s
                continue
            if s != blank:
                if idx2char:
                    chars.append(idx2char.get(int(s), ''))
                else:
                    chars.append(str(int(s)))
            prev = s
        results.append(''.join(chars))
    return results

# ----------------------------
# 输入视频 -> mouth frames (T, H, W)
# 优先级： 1) 已有 .npz (mouth patches) 2) 项目裁嘴函数 3) 简易dlib/opencv裁嘴回退
# ----------------------------
def load_mouth_patches_from_npz(npz_path: str) -> np.ndarray:
    data = np.load(npz_path)
    # 预期 key 为 'data'（项目中保存 mouth patches 时常用）
    if 'data' in data:
        arr = data['data']  # shape T x H x W (可能为 grayscale)
    else:
        # 如果是数组直接读
        arr = data[list(data.files)[0]]
    # convert to HWC or THW? we expect T x H x W
    return arr

def simple_mouth_crop_from_video(video_path: str, desired_size=(96,96)) -> np.ndarray:
    """
    最后手段：用 OpenCV HaarCascade 人脸检测，然后估算嘴部 ROI。
    这个方法不如专用裁嘴脚本精确，但方便快速演示。
    返回: numpy array shape (T, H, W) 灰度 0..1 float32
    """
    face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')
    cap = cv2.VideoCapture(video_path)
    frames = []
    ok, frame = cap.read()
    if not ok:
        raise RuntimeError("无法打开视频文件: " + video_path)
    while ok:
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        faces = face_cascade.detectMultiScale(gray, 1.1, 4)
        if len(faces) == 0:
            # fallback: center crop
            h, w = gray.shape
            cx, cy = w//2, h//2 + h//8
            size = min(w, h)//3
            x1 = max(cx - size//2, 0); y1 = max(cy - size//2, 0)
            x2 = min(cx + size//2, w); y2 = min(cy + size//2, h)
            roi = gray[y1:y2, x1:x2]
        else:
            # 选第一个 face，估算嘴部在脸下半部分
            (x, y, fw, fh) = faces[0]
            mx = x; my = y + int(fh * 0.55)
            mw = fw; mh = int(fh * 0.33)
            x1 = max(mx, 0); y1 = max(my, 0)
            x2 = min(mx + mw, gray.shape[1]); y2 = min(my + mh, gray.shape[0])
            roi = gray[y1:y2, x1:x2]
        try:
            roi_resized = cv2.resize(roi, desired_size)
        except Exception:
            roi_resized = cv2.resize(gray, desired_size)
        frames.append(roi_resized.astype(np.float32) / 255.0)
        ok, frame = cap.read()
    cap.release()
    arr = np.stack(frames, axis=0)  # T x H x W
    return arr

def try_project_crop_module(video_path: str, desired_size=(96,96)) -> np.ndarray:
    """
    如果你的项目里有个 crop_mouth_from_video.py 并暴露函数，我们可以尝试 import 它并调用。
    你需要根据你本地裁嘴脚本修改下面的调用细节（函数名与返回值）。
    我在这里示例一个常见签名：crop_video_to_npz(video_path, out_npz)
    如果 import 不成功或函数名不对，脚本会抛异常，调用方应回退到 simple_mouth_crop_from_video。
    """
    # 下面尝试 import（模块名基于脚本路径）
    script_path = PROJECT_CROP_SCRIPT
    if not script_path or not os.path.exists(script_path):
        raise FileNotFoundError("项目裁嘴脚本不存在: " + str(script_path))
    # 把脚本路径加入 sys.path 并 import（假设脚本可以被 import）
    script_dir = os.path.dirname(script_path)
    if script_dir not in sys.path:
        sys.path.insert(0, script_dir)
    modname = os.path.splitext(os.path.basename(script_path))[0]
    mod = __import__(modname)
    # --- 下面两行很可能需要你本地调整 ---
    # 假定你的脚本提供一个函数 crop_video_to_mouth_npz(video_path, out_npz) 或 crop_mouth_from_video(video_path)
    # 如果不同，请把这部分改成对应调用
    if hasattr(mod, 'crop_video_to_mouth_npz'):
        tmp_npz = '/tmp/visual_mouth_tmp.npz'
        mod.crop_video_to_mouth_npz(video_path, tmp_npz)
        arr = load_mouth_patches_from_npz(tmp_npz)
        return arr
    elif hasattr(mod, 'crop_mouth_from_video'):
        # 假设此函数返回 np.array of (T,H,W)
        arr = mod.crop_mouth_from_video(video_path)
        return arr
    else:
        raise AttributeError("找不到预期的裁嘴函数，脚本中没有 crop_video_to_mouth_npz 或 crop_mouth_from_video")

# ----------------------------
# 主预测流程
# ----------------------------
def prepare_input_tensor(mouth_arr: np.ndarray) -> Tuple[torch.Tensor, List[int]]:
    """
    mouth_arr: T x H x W (float32 0..1) or T x H x W x C (we use first channel if color)
    返回：
      input_tensor: torch.FloatTensor shape (1, T, H, W)  或者 (1, 1, T, H, W) 视 model.forward 要求而定
      lengths: [T]
    本项目 main.py 中常见的调用是：
      model(torch.FloatTensor(data)[None, None, :, :, :].cuda(), lengths=[T])
    这里我们返回 (data_tensor, lengths)
    """
    # if color gray handling
    if mouth_arr.ndim == 4:
        # T,H,W,C -> convert to grayscale
        mouth_arr = mouth_arr[..., 0]
    # ensure float32 0..1
    if mouth_arr.dtype != np.float32:
        mouth_arr = mouth_arr.astype(np.float32) / 255.0
    T, H, W = mouth_arr.shape
    # Some models expect 1xT xH xW with batch dim and channel dim
    data_tensor = torch.FloatTensor(mouth_arr).unsqueeze(0).unsqueeze(0)  # (1,1,T,H,W)
    return data_tensor, [T]

def overlay_text_on_frame(frame: np.ndarray, text: str, pos=(10,30)):
    cv2.putText(frame, text, pos, cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0,255,0), 2, cv2.LINE_AA)

def run_visualize(args):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    assert args.config_path and os.path.isfile(args.config_path), "--config-path 必须给出"
    # 把 config 路径传给 main 中的 args (如果 get_model_from_json() 依赖全局 args)
    # 这里假设 main.load_args() 会读取 sys.argv，所以我们也设置环境变量方式
    # 更保守的做法：直接用 get_model_from_json()，并在 main.py 中已实现读取 args.config_path
    if get_model_from_json is None:
        raise RuntimeError("无法 import get_model_from_json()，请确保 main.py 在项目路径并可 import")

    # set global argv so get_model_from_json can find args.config_path if它依赖 argparse globals
    sys.argv = [sys.argv[0], '--config-path', args.config_path]
    model = get_model_from_json().to(device)
    # load weights if provided
    if args.ckpt:
        assert os.path.exists(args.ckpt), "checkpoint 不存在: " + args.ckpt
        checkpoint = torch.load(args.ckpt, map_location=device)
        # 尝试原地加载 state_dict（兼容 allow_size_mismatch 选项未处理）
        if 'model_state_dict' in checkpoint:
            state = checkpoint['model_state_dict']
        else:
            state = checkpoint
        model.load_state_dict(state, strict=False)
        print("加载 checkpoint 成功:", args.ckpt)

    # load labels if provided (用于 LRW 单词分类)
    idx2word = None
    if args.labels and os.path.isfile(args.labels):
        labels = load_labels(args.labels)
        idx2word = {i: w for i, w in enumerate(labels)}

    # 如果用户传入 mouth npz 则优先使用
    if args.mouth_npy:
        mouth_arr = load_mouth_patches_from_npz(args.mouth_npy)
    else:
        # 1) 尝试项目裁嘴模块
        mouth_arr = None
        if args.use_project_crop and os.path.exists(PROJECT_CROP_SCRIPT):
            try:
                mouth_arr = try_project_crop_module(args.video)
            except Exception as e:
                print("项目裁嘴模块调用失败，回退到简单裁嘴（OpenCV）。错误：", e)
        if mouth_arr is None:
            print("使用简单裁嘴（OpenCV HaarCascade 回退）来生成 mouth patches，效果可能不如项目自带脚本。")
            mouth_arr = simple_mouth_crop_from_video(args.video)

    # 现在我们有 mouth_arr: (T,H,W)
    data_tensor, lengths = prepare_input_tensor(mouth_arr)
    data_tensor = data_tensor.to(device)

    model.eval()
    with torch.no_grad():
        # main.py 的模型常常期望输入形状 (B,1,T,H,W) 以及 lengths
        outputs = model(data_tensor, lengths=lengths)
        # 两种返回：
        # 1) 直接是分类 logits (B, num_classes)
        # 2) (cls_logits, (ctc_logits, ctc_log_probs, ctc_lengths))
        if isinstance(outputs, tuple) and len(outputs) == 2:
            cls_logits, ctc_tuple = outputs
            # ctc_tuple: (ctc_logits, ctc_log_probs, ctc_lengths)
            ctc_logits, ctc_log_probs, ctc_lengths = ctc_tuple
            # decode ctc greedy
            # ensure ctc_log_probs on cpu
            cp_log_probs = ctc_log_probs.detach().cpu()
            text = greedy_ctc_decode_from_log_probs(cp_log_probs, ctc_lengths, idx2char=args.ctc_idx2char if args.ctc_idx2char else None, blank=args.ctc_blank)
            cls_pred_idx = torch.argmax(F.softmax(cls_logits, dim=1), dim=1).cpu().item()
            cls_word = idx2word.get(cls_pred_idx, str(cls_pred_idx)) if idx2word else str(cls_pred_idx)
            print("分类预测（word-level）:", cls_word)
            print("CTC 预测（greedy）:", text)
            final_text = "CTC:" + (text[0] if isinstance(text, list) else str(text))
        else:
            # 单输出 classification
            cls_logits = outputs
            cls_prob = F.softmax(cls_logits, dim=1)
            cls_idx = torch.argmax(cls_prob, dim=1).cpu().item()
            cls_word = idx2word.get(cls_idx, str(cls_idx)) if idx2word else str(cls_idx)
            print("分类预测（word-level）:", cls_word)
            final_text = cls_word

    # 可视化：在原视频上叠加 final_text 并播放/保存
    cap = cv2.VideoCapture(args.video)
    fps = cap.get(cv2.CAP_PROP_FPS) if cap.get(cv2.CAP_PROP_FPS) > 0 else 25
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    out_writer = None
    if args.out:
        out_writer = cv2.VideoWriter(args.out, fourcc, fps, (width, height))

    # 逐帧显示并在角落写预测文本
    idx = 0
    ok, frame = cap.read()
    while ok:
        overlay_text_on_frame(frame, final_text, pos=(10, 40))
        cv2.imshow('vis', frame)
        if out_writer:
            out_writer.write(frame)
        if cv2.waitKey(int(1000 / fps)) & 0xFF == ord('q'):
            break
        ok, frame = cap.read()
        idx += 1

    cap.release()
    if out_writer:
        out_writer.release()
        print("可视化视频已保存到：", args.out)
    cv2.destroyAllWindows()


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--video', type=str, required=True, help='input video path')
    parser.add_argument('--config-path', type=str, required=True, help='model json config path (same as used in training)')
    parser.add_argument('--ckpt', type=str, default=None, help='model checkpoint path (pth)')
    parser.add_argument('--labels', type=str, default=None, help='labels txt (for LRW word mapping)')
    parser.add_argument('--mouth-npy', type=str, default=None, help='如果你已经有 mouth patches 的 npz 文件，传此参数优先使用')
    parser.add_argument('--out', type=str, default=None, help='保存可视化视频路径（可选）')
    parser.add_argument('--use-project-crop', action='store_true', help='优先尝试调用项目自带的裁嘴脚本（需要你修改 PROJECT_CROP_SCRIPT 路径）')
    parser.add_argument('--ctc-blank', type=int, default=0, help='CTC blank index')
    parser.add_argument('--ctc-idx2char', type=str, default=None, help='如果使用 CTC，传 idx2char 的 json/py 文件路径（键为 index->字符），或留空以显示数字索引')
    args = parser.parse_args()
    # 若传入 ctc idx2char 文件，为简单起见支持 py 文件，里面定义 idx2char = {0:"",1:"A",...}
    if args.ctc_idx2char and os.path.exists(args.ctc_idx2char):
        # 动态 import
        p = os.path.abspath(args.ctc_idx2char)
        d = os.path.dirname(p)
        if d not in sys.path:
            sys.path.insert(0, d)
        modname = os.path.splitext(os.path.basename(p))[0]
        mod = __import__(modname)
        if hasattr(mod, 'idx2char'):
            args.ctc_idx2char = getattr(mod, 'idx2char')
        else:
            print("ctc idx2char 文件未找到 idx2char 变量，忽略。")
            args.ctc_idx2char = None
    run_visualize(args)