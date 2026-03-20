#! /usr/bin/env python
# -*- coding: utf-8 -*-

# Copyright 2020 Imperial College London (Pingchuan Ma)
# Apache 2.0  (http://www.apache.org/licenses/LICENSE-2.0)

""" TCN for lipreading"""

import os
import time
import random
import argparse
import numpy as np
from tqdm import tqdm

import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt
import cv2

import torch
import torch.nn as nn
import torch.nn.functional as F

from lipreading.utils import get_save_folder
from lipreading.utils import load_json, save2npz
from lipreading.utils import load_model, CheckpointSaver
from lipreading.utils import get_logger, update_logger_batch
from lipreading.utils import showLR, calculateNorm2, AverageMeter
from lipreading.model import Lipreading
from lipreading.mixup import mixup_data, mixup_criterion
from lipreading.optim_utils import get_optimizer, CosineScheduler
from lipreading.dataloaders import get_data_loaders, get_preprocessing_pipelines

if torch.backends.mps.is_available():
    device = torch.device("mps")

elif torch.cuda.is_available():
    device = torch.device("cuda")

else:
    device = torch.device("cpu")


def load_args(default_config=None):
    parser = argparse.ArgumentParser(description='Pytorch Lipreading ')
    # -- dataset config
    parser.add_argument('--dataset', default='lrw', help='dataset selection')
    parser.add_argument('--num-classes', type=int, default=500, help='Number of classes')
    parser.add_argument('--modality', default='video', choices=['video', 'audio'], help='choose the modality')
    # -- directory
    parser.add_argument('--data-dir', default='./datasets/LRW_h96w96_mouth_crop_gray', help='Loaded data directory')
    parser.add_argument('--label-path', type=str, default='./labels/500WordsSortedList.txt',
                        help='Path to txt file with labels')
    parser.add_argument('--annonation-direc', default=None, help='Loaded data directory')
    # -- model config
    parser.add_argument('--backbone-type', type=str, default='resnet', choices=['resnet', 'shufflenet'],
                        help='Architecture used for backbone')
    parser.add_argument('--relu-type', type=str, default='relu', choices=['relu', 'prelu'], help='what relu to use')
    parser.add_argument('--width-mult', type=float, default=1.0, help='Width multiplier for mobilenets and shufflenets')
    # -- TCN config
    parser.add_argument('--tcn-kernel-size', type=int, nargs="+", help='Kernel to be used for the TCN module')
    parser.add_argument('--tcn-num-layers', type=int, default=4, help='Number of layers on the TCN module')
    parser.add_argument('--tcn-dropout', type=float, default=0.2, help='Dropout value for the TCN module')
    parser.add_argument('--tcn-dwpw', default=False, action='store_true',
                        help='If True, use the depthwise seperable convolution in TCN architecture')
    parser.add_argument('--tcn-width-mult', type=int, default=1, help='TCN width multiplier')
    # -- DenseTCN config
    parser.add_argument('--densetcn-block-config', type=int, nargs="+",
                        help='number of denselayer for each denseTCN block')
    parser.add_argument('--densetcn-kernel-size-set', type=int, nargs="+",
                        help='kernel size set for each denseTCN block')
    parser.add_argument('--densetcn-dilation-size-set', type=int, nargs="+",
                        help='dilation size set for each denseTCN block')
    parser.add_argument('--densetcn-growth-rate-set', type=int, nargs="+", help='growth rate for DenseTCN')
    parser.add_argument('--densetcn-dropout', default=0.2, type=float, help='Dropout value for DenseTCN')
    parser.add_argument('--densetcn-reduced-size', default=256, type=int,
                        help='the feature dim for the output of reduce layer')
    parser.add_argument('--densetcn-se', default=False, action='store_true', help='If True, enable SE in DenseTCN')
    parser.add_argument('--densetcn-condense', default=False, action='store_true', help='If True, enable condenseTCN')

    # -- TD3Net config
    parser.add_argument('--td3-B', type=int, default=4, help='number of TD3 blocks')
    parser.add_argument('--td3-N', type=int, default=10, help='number of TD2 blocks per TD3 block')
    parser.add_argument('--td3-L', type=int, default=5, help='number of layers per TD2 block')
    parser.add_argument('--td3-k', type=int, default=48, help='growth rate k')
    parser.add_argument('--td3-t', type=float, default=0.5, help='transition ratio t')
    parser.add_argument('--td3-c', type=float, default=0.5, help='compression ratio c')
    parser.add_argument('--td3-dropout', type=float, default=0.1, help='dropout in TD3Net')
    # -- train
    # 修改训练日志保存名字
    parser.add_argument('--training-mode', default='tcn', help='tcn')
    parser.add_argument('--batch-size', type=int, default=32, help='Mini-batch size')
    parser.add_argument('--optimizer', type=str, default='adamw', choices=['adam', 'sgd', 'adamw'])
    parser.add_argument('--lr', default=3e-4, type=float, help='initial learning rate')
    parser.add_argument('--init-epoch', default=0, type=int, help='epoch to start at')
    parser.add_argument('--epochs', default=80, type=int, help='number of epochs')
    parser.add_argument('--test', default=False, action='store_true', help='training mode')
    # -- mixup
    parser.add_argument('--alpha', default=0.2, type=float, help='interpolation strength (uniform=1., ERM=0.)')
    # -- test
    parser.add_argument('--model-path', type=str, default=None, help='Pretrained model pathname')
    parser.add_argument('--allow-size-mismatch', default=False, action='store_true',
                        help='If True, allows to init from model with mismatching weight tensors. Useful to init from model with diff. number of classes')
    # -- feature extractor
    parser.add_argument('--extract-feats', default=False, action='store_true', help='Feature extractor')
    parser.add_argument('--mouth-patch-path', type=str, default=None,
                        help='Path to the mouth ROIs, assuming the file is saved as numpy.array')
    parser.add_argument('--mouth-embedding-out-path', type=str, default=None,
                        help='Save mouth embeddings to a specificed path')
    # -- json pathname
    parser.add_argument('--config-path', type=str, default=None, help='Model configuration with json format')
    # -- other vars
    parser.add_argument('--interval', default=50, type=int, help='display interval')
    parser.add_argument('--workers', default=8, type=int, help='number of data loading workers')
    # paths
    parser.add_argument('--logging-dir', type=str, default='./train_logs',
                        help='path to the directory in which to save the log file')
    # use boundaries
    parser.add_argument('--use-boundary', default=False, action='store_true',
                        help='include hard border at the testing stage.')

    args = parser.parse_args()
    return args


args = load_args()

torch.manual_seed(1)
np.random.seed(1)
random.seed(1)
torch.backends.cudnn.benchmark = True


def extract_feats(model):
    """
    rtype: FloatTensor：给一个嘴部ROI序列.npz，返回最终输出（如果extract_feats=True，返回的是特征，不是logits）
    """
    model.eval()
    preprocessing_func = get_preprocessing_pipelines()['test']
    data = preprocessing_func(np.load(args.mouth_patch_path)['data'])  # data: TxHxW
    input_tensor = torch.FloatTensor(data)[None, None, :, :, :].to(device)
    return model(input_tensor, lengths=[data.shape[0]])


# --- 可视化特征图辅助函数 ---
def visualize_feature_maps(model, mouth_patch_path, save_dir, target_layer, max_frames=8):
    """可视化某一层特征图，生成类似论文中热力图效果。
        参数：
        model: 已加载好权重的 Lipreading 模型（已在 CUDA 上）
        mouth_patch_path: 预处理好的嘴部 ROI 序列 .npz 路径（与 extract_feats 相同格式）
        save_dir: 保存可视化图片的目录
        target_layer: 需要 hook 的卷积层/子模块，例如 model.frontend3D 的某个子层
        max_frames: 最多可视化多少帧

    使用方法示例（在你自己的脚本中）：
        >>> layer = model.frontend3D[0]  # 举例：选第一层 3D 卷积
        >>> visualize_feature_maps(model, 'sample.npz', './vis', layer)
    """
    model.eval()

    os.makedirs(save_dir, exist_ok=True)

    # 注册 forward hook，抓取特征图
    activations = {}

    def hook_fn(module, input, output):
        # output 形状通常为 (B, C, T, H, W) 或 (B, C, H, W)
        activations['feat'] = output.detach().cpu()

    handle = target_layer.register_forward_hook(hook_fn)

    # 预处理输入，与 extract_feats 一致
    preprocessing_func = get_preprocessing_pipelines()['test']
    data = preprocessing_func(np.load(mouth_patch_path)['data'])  # data: TxHxW，已经做了归一化/裁剪等

    input_tensor = torch.FloatTensor(data)[None, None, :, :, :].to(device)
    lengths = [data.shape[0]]

    with torch.no_grad():
        _ = model(input_tensor, lengths=lengths)

    handle.remove()

    if 'feat' not in activations:
        raise RuntimeError('Hook 没有捕获到特征图，请确认 target_layer 是否被正确注册。')

    feat = activations['feat']  # 可能是 5D 或 4D
    # 只取 batch 中的第一个样本
    if feat.dim() == 5:
        # (B, C, T, H, W) -> (C, T, H, W)
        feat = feat[0]
    elif feat.dim() == 4:
        # (B, C, H, W)，当作单帧：在 T 维上补一个维度
        feat = feat[0][:, None, :, :]  # (C, 1, H, W)
    else:
        raise ValueError(f'不支持的特征图维度: {feat.shape}')

    C, T_feat, H_feat, W_feat = feat.shape
    T = data.shape[0]
    num_frames = min(max_frames, min(T, T_feat))

    # 把原始灰度帧恢复到 [0,1] 便于可视化
    data_vis = data.copy()
    data_vis = (data_vis - data_vis.min()) / (data_vis.max() - data_vis.min() + 1e-8)

    # 生成一个包含两行 num_frames 列的图：第一行原始嘴部图像，第二行叠加热力图
    fig, axes = plt.subplots(2, num_frames, figsize=(1.6 * num_frames, 3.2))

    for t in range(num_frames):
        # 对应时间步：简单地截断到 min(T, T_feat)
        orig_idx = int(t * T / num_frames)
        feat_idx = int(t * T_feat / num_frames)

        frame_gray = data_vis[orig_idx]  # (H, W)
        fmap = feat[:, feat_idx, :, :]  # (C, H_feat, W_feat)

        # 通道平均得到单通道热力图
        heatmap = fmap.mean(dim=0).numpy()
        heatmap -= heatmap.min()
        if heatmap.max() > 0:
            heatmap /= heatmap.max()

        # resize 到原始 96x96 嘴部 patch 大小
        h, w = frame_gray.shape
        heatmap_resized = cv2.resize(heatmap, (w, h))

        # 上：原始帧
        ax_top = axes[0, t]
        ax_top.imshow(frame_gray, cmap='gray')
        ax_top.axis('off')

        # 下：叠加热力图
        ax_bottom = axes[1, t]
        ax_bottom.imshow(frame_gray, cmap='gray')
        ax_bottom.imshow(heatmap_resized, cmap='jet', alpha=0.5)
        ax_bottom.axis('off')

    axes[0, 0].set_ylabel('原始帧', fontsize=10)
    axes[1, 0].set_ylabel('特征图', fontsize=10)
    plt.tight_layout()

    out_path = os.path.join(save_dir, 'feature_maps.png')
    plt.savefig(out_path, dpi=300)
    plt.close(fig)

    print(f'特征可视化已保存到: {out_path}')


def evaluate(model, dset_loader, criterion):
    """
    在验证/测试集上评估模型：
    - 使用 tqdm 显示进度条
    - 进度条上动态显示当前平均 loss 和 acc
    """
    model.eval()

    running_loss = 0.0
    running_corrects = 0.0
    dataset_size = len(dset_loader.dataset)
    seen_samples = 0  # 已累计样本数，用来算平均值

    with torch.no_grad():
        # 包一层 tqdm，后面用 set_postfix 在线更新指标
        progress_bar = tqdm(dset_loader, desc='Evaluating', leave=False)
        for batch_idx, data in enumerate(progress_bar):
            if args.use_boundary:
                input, lengths, labels, boundaries = data
                boundaries = boundaries.to(device)
            else:
                input, lengths, labels = data
                boundaries = None

            # to device
            input = input.unsqueeze(1).to(device)
            labels = labels.to(device)

            logits = model(input, lengths=lengths, boundaries=boundaries)  # (B,T,H,W)->(B,1,T,H,W)
            _, preds = torch.max(F.softmax(logits, dim=1).data, dim=1)  # 找到每个样本预测的类别索引

            batch_size = input.size(0)
            running_corrects += preds.eq(labels.view_as(preds)).sum().item()  # 累计预测正确数

            loss = criterion(logits, labels)
            running_loss += loss.item() * batch_size  # 累计总 loss
            seen_samples += batch_size

            # 当前平均 loss / acc
            avg_loss = running_loss / seen_samples
            avg_acc = running_corrects / seen_samples

            # 在 tqdm 进度条上显示
            progress_bar.set_postfix({
                'loss': f'{avg_loss:.4f}',
                'acc': f'{avg_acc:.4f}'
            })

    # 打印整套数据的最终 CR
    print(f"{dataset_size} in total\tCR: {running_corrects / dataset_size}")
    return running_corrects / dataset_size, running_loss / dataset_size


def train(model, dset_loader, criterion, epoch, optimizer, logger):
    data_time = AverageMeter()
    batch_time = AverageMeter()

    lr = showLR(optimizer)

    logger.info('-' * 10)
    logger.info(f"Epoch {epoch}/{args.epochs - 1}")
    logger.info(f"Current learning rate: {lr}")

    model.train()
    running_loss = 0.
    running_corrects = 0.
    running_all = 0.

    end = time.time()
    for batch_idx, data in enumerate(dset_loader):

        if args.use_boundary:
            input, lengths, labels, boundaries = data
            boundaries = boundaries.to(device)
        else:
            input, lengths, labels = data
            boundaries = None

        # # ====== DEBUG：放在 input 已经赋值之后 ======
        # if batch_idx == 0 and epoch == 0:
        #     print("[DEBUG] input dtype:", input.dtype)
        #     print("[DEBUG] input shape:", input.shape)
        #     print(
        #         "[DEBUG] input min/max/mean:",
        #         input.min().item(),
        #         input.max().item(),
        #         input.mean().item()
        #     )

        # measure data loading time
        data_time.update(time.time() - end)

        # -- mixup
        # input, labels_a, labels_b, lam = mixup_data(input, labels, args.alpha)
        # labels_a, labels_b = labels_a.to(device), labels_b.to(device)
        # ====== Mixup warm-up（精确插入点）======
        if epoch < 10:
            lam = 1.0
            labels_a = labels
            labels_b = labels
            input = input
        else:
            input, labels_a, labels_b, lam = mixup_data(input, labels, args.alpha)

        labels_a = labels_a.to(device)
        labels_b = labels_b.to(device)
        # ========================================
        optimizer.zero_grad()

        logits = model(
            input.unsqueeze(1).to(device),
            lengths=lengths,
            boundaries=boundaries
        )

        loss_func = mixup_criterion(labels_a, labels_b, lam)
        loss = loss_func(criterion, logits)

        loss.backward()
        optimizer.step()

        # measure elapsed time
        batch_time.update(time.time() - end)
        end = time.time()
        # -- compute running performance
        _, predicted = torch.max(F.softmax(logits, dim=1).data, dim=1)
        running_loss += loss.item() * input.size(0)
        running_corrects += lam * predicted.eq(labels_a.view_as(predicted)).sum().item() + (1 - lam) * predicted.eq(
            labels_b.view_as(predicted)).sum().item()
        running_all += input.size(0)
        # -- log intermediate results
        if batch_idx % args.interval == 0 or (batch_idx == len(dset_loader) - 1):
            update_logger_batch(args, logger, dset_loader, batch_idx, running_loss, running_corrects, running_all,
                                batch_time, data_time)
        # 绘制损失准确率曲线
        # 整个 epoch 的平均 loss / acc
        epoch_loss = running_loss / running_all if running_all > 0 else 0.0
        epoch_acc = running_corrects / running_all if running_all > 0 else 0.0

    return model, epoch_loss, epoch_acc


# --- 绘制训练/验证曲线 ---
def plot_training_curves(train_losses, val_losses, train_accs, val_accs, save_dir):
    """使用 matplotlib 绘制训练/验证的 loss 和 acc 曲线，并保存到指定目录。

    会在 save_dir 下生成两张图片：
        - loss_curves.png
        - acc_curves.png
    """
    os.makedirs(save_dir, exist_ok=True)
    epochs = range(1, len(train_losses) + 1)

    # 1) Loss 曲线
    plt.figure()
    plt.plot(epochs, train_losses, label='Train Loss')
    plt.plot(epochs, val_losses, label='Val Loss')
    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    plt.grid(True)
    plt.legend()
    plt.tight_layout()
    loss_path = os.path.join(save_dir, 'loss_curves.png')
    plt.savefig(loss_path, dpi=300)
    plt.close()

    # 2) Accuracy 曲线
    plt.figure()
    plt.plot(epochs, train_accs, label='Train Acc')
    plt.plot(epochs, val_accs, label='Val Acc')
    plt.xlabel('Epoch')
    plt.ylabel('Accuracy')
    plt.ylim(0.0, 1.0)
    plt.grid(True)
    plt.legend()
    plt.tight_layout()
    acc_path = os.path.join(save_dir, 'acc_curves.png')
    plt.savefig(acc_path, dpi=300)
    plt.close()

    print(f'训练曲线已保存到: {loss_path} 和 {acc_path}')


def get_model_from_json():
    assert args.config_path.endswith('.json') and os.path.isfile(args.config_path), \
        f"'.json' config path does not exist. Path input: {args.config_path}"
    args_loaded = load_json(args.config_path)
    args.backbone_type = args_loaded['backbone_type']
    args.width_mult = args_loaded['width_mult']
    args.relu_type = args_loaded['relu_type']
    args.use_boundary = args_loaded.get("use_boundary", False)
    # ====== TD3Net temporal backend config ======
    if args_loaded.get('td3_base_channels', None) is not None:
        TD3_options = {
            'backend_type': 'td3net',

            # TD3Net 核心结构
            'base_channels': args_loaded.get('td3_base_channels', 192),
            'blocks': args_loaded.get('td3_blocks', 3),
            'N': args_loaded.get('td3_N', 4),
            'L': args_loaded.get('td3_L', 4),
            'growth': args_loaded.get('td3_growth', 40),

            # 可选参数
            'kernel_size': args_loaded.get('td3_kernel_size', 3),
            'dropout': args_loaded.get('td3_dropout', 0.1),
        }
    else:
        TD3_options = {}
    if args_loaded.get('tcn_num_layers', ''):
        tcn_options = {'num_layers': args_loaded['tcn_num_layers'],
                       'kernel_size': args_loaded['tcn_kernel_size'],
                       'dropout': args_loaded['tcn_dropout'],
                       'dwpw': args_loaded['tcn_dwpw'],
                       'width_mult': args_loaded['tcn_width_mult'],
                       'backend_type': args_loaded.get['tcn_backend_type', 'tcn'],
                       'd_model': args_loaded.get['tcn_d_model', 512],
                       'n_head': args_loaded.get['tcn_n_head', 4],
                       'dim_feedforward': args_loaded.get['tcn_dim_feedforward', 1024],
                       }
    else:
        tcn_options = {}

    if args_loaded.get('densetcn_block_config', ''):
        densetcn_options = {'block_config': args_loaded['densetcn_block_config'],
                            'growth_rate_set': args_loaded['densetcn_growth_rate_set'],
                            'reduced_size': args_loaded['densetcn_reduced_size'],
                            'kernel_size_set': args_loaded['densetcn_kernel_size_set'],
                            'dilation_size_set': args_loaded['densetcn_dilation_size_set'],
                            'squeeze_excitation': args_loaded['densetcn_se'],
                            'dropout': args_loaded['densetcn_dropout'],
                            }
    else:
        densetcn_options = {}
    if args_loaded.get('td3_B', None) is not None:
        TD3_g_options = {
            'B': args_loaded.get('td3_B', 4),
            'N': args_loaded.get('td3_N', 10),
            'L': args_loaded.get('td3_L', 5),
            'k': args_loaded.get('td3_k', 48),
            't': args_loaded.get('td3_t', 0.5),
            'c': args_loaded.get('td3_c', 0.5),
            'dropout': args_loaded.get('td3_dropout', 0.1),
        }
    else:
        TD3_g_options = {}

        # --- 新增 APAT 配置解析 ---
    if args_loaded.get('apat_hidden_dim', ''):
        apat_options = {
            'hidden_dim': args_loaded['apat_hidden_dim'],
            'num_layers': args_loaded['apat_num_layers'],
            'nhead': args_loaded['apat_nhead'],
            'dropout': args_loaded.get('apat_dropout', 0.1)
        }
    else:
        apat_options = {}

    hidden_dim = args_loaded.get('hidden_dim', 256)

    model = Lipreading(modality=args.modality,
                       hidden_dim=hidden_dim,
                       num_classes=args.num_classes,
                       apat_options=apat_options,
                       tcn_options=tcn_options,
                       densetcn_options=densetcn_options,
                       TD3_options=TD3_options,
                       TD3_g_options=TD3_g_options,
                       backbone_type=args.backbone_type,
                       relu_type=args.relu_type,
                       width_mult=args.width_mult,
                       use_boundary=args.use_boundary,
                       extract_feats=args.extract_feats).to(device)
    model = model

    # ================= [模型选择配置] =================

    # 1. 确定当前使用的是哪个时序模块
    if densetcn_options:
        temporal_type = "DenseTCN"
    elif apat_options:
        temporal_type = "APAT"
    elif TD3_options:
        temporal_type = "TD3Net"
    elif TD3_g_options:
        temporal_type = "TD3gemininet"
    else:
        temporal_type = "None"

    # 2. 打印配置信息
    print(f"\n🚀 Model Configuration:")
    print(f"   - Backbone: {args.backbone_type}")
    print(f"   - Temporal Module: {temporal_type}")
    print(f"   - Use Boundary: {args.use_boundary}")
    print(f"   - Num Classes: {args.num_classes}")
    print(f"   - Device: {device}\n")

    # ======================================================
    calculateNorm2(model)
    return model


def main():
    # -- logging
    save_path = get_save_folder(args)
    print(f"Model and log being saved in: {save_path}")
    logger = get_logger(args, save_path)
    ckpt_saver = CheckpointSaver(save_path)

    # -- get model
    model = get_model_from_json()
    # -- get dataset iterators
    dset_loaders = get_data_loaders(args)
    # -- get loss function
    criterion = nn.CrossEntropyLoss()
    # -- get optimizer
    optimizer = get_optimizer(args, optim_policies=model.parameters())
    # -- get learning rate scheduler
    scheduler = CosineScheduler(args.lr, args.epochs)

    # 记录每个 epoch 的训练 / 验证指标，便于画曲线
    train_losses, val_losses = [], []
    train_accs, val_accs = [], []

    if args.model_path:
        assert os.path.isfile(args.model_path), \
            f"Model path does not exist. Path input: {args.model_path}"
        # resume from checkpoint
        if args.init_epoch > 0:
            model, optimizer, epoch_idx, ckpt_dict = load_model(args.model_path, model, optimizer)
            args.init_epoch = epoch_idx
            ckpt_saver.set_best_from_ckpt(ckpt_dict)
            logger.info(f'Model and states have been successfully loaded from {args.model_path}')
        # init from trained model
        else:
            model = load_model(args.model_path, model, allow_size_mismatch=args.allow_size_mismatch)
            logger.info(f'Model has been successfully loaded from {args.model_path}')
        # feature extraction
        if args.mouth_patch_path:
            save2npz(args.mouth_embedding_out_path, data=extract_feats(model).cpu().detach().numpy())
            return
        # if test-time, performance on test partition and exit. Otherwise, performance on validation and continue (sanity check for reload)
        if args.test:
            acc_avg_test, loss_avg_test = evaluate(model, dset_loaders['test'], criterion)
            logger.info(
                f"Test-time performance on partition {'test'}: Loss: {loss_avg_test:.4f}\tAcc:{acc_avg_test:.4f}")
            return

    # -- fix learning rate after loading the ckeckpoint (latency)
    if args.model_path and args.init_epoch > 0:
        scheduler.adjust_lr(optimizer, args.init_epoch - 1)

    epoch = args.init_epoch

    while epoch < args.epochs:
        model, train_loss, train_acc = train(model, dset_loaders['train'], criterion, epoch, optimizer, logger)
        acc_avg_val, loss_avg_val = evaluate(model, dset_loaders['val'], criterion)

        # 记录本轮的指标
        train_losses.append(train_loss)
        train_accs.append(train_acc)
        val_losses.append(loss_avg_val)
        val_accs.append(acc_avg_val)

        logger.info(
            f"{'val'} Epoch:\t{epoch:2}\tLoss val: {loss_avg_val:.4f}\tAcc val:{acc_avg_val:.4f}, LR: {showLR(optimizer)}")
        # -- save checkpoint
        save_dict = {
            'epoch_idx': epoch + 1,
            'model_state_dict': model.state_dict(),
            'optimizer_state_dict': optimizer.state_dict()
        }
        ckpt_saver.save(save_dict, acc_avg_val)
        scheduler.adjust_lr(optimizer, epoch)
        epoch += 1

    # 训练全部结束后，根据历史指标画出 loss / acc 曲线
    plot_training_curves(train_losses, val_losses, train_accs, val_accs, save_path)

    # -- evaluate best-performing epoch on test partition
    best_fp = os.path.join(ckpt_saver.save_dir, ckpt_saver.best_fn)
    _ = load_model(best_fp, model)
    acc_avg_test, loss_avg_test = evaluate(model, dset_loaders['test'], criterion)
    logger.info(f"Test time performance of best epoch: {acc_avg_test} (loss: {loss_avg_test})")


if __name__ == '__main__':
    main()
    print("args.num_classes =", args.num_classes)
