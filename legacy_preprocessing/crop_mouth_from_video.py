#! /usr/bin/env python
# -*- coding: utf-8 -*-

# Copyright 2020 Imperial College London (Pingchuan Ma)
# Apache 2.0  (http://www.apache.org/licenses/LICENSE-2.0)

""" Crop Mouth ROIs from videos for lipreading"""
"""这个脚本整体是唇读预处理的pipeline：读取视频列表，加载landmarks，插值平滑，对齐脸部，裁剪嘴部，保存为npz。"""
import os
import cv2
import glob
import argparse
import numpy as np
from collections import deque

from utils import *
from transform import *


def load_args(default_config=None):
    parser = argparse.ArgumentParser(description='Lipreading Pre-processing')
    # -- utils
    parser.add_argument('--video-direc', default=None, help='raw video directory')
    parser.add_argument('--landmark-direc', default=None, help='landmark directory')
    parser.add_argument('--filename-path', default='./lrw500_detected_face.csv', help='list of detected video and its subject ID')
    parser.add_argument('--save-direc', default=None, help='the directory of saving mouth ROIs')
    # -- mean face utils
    parser.add_argument('--mean-face', default='./20words_mean_face.npy', help='mean face pathname')
    # -- mouthROIs utils
    parser.add_argument('--crop-width', default=96, type=int, help='the width of mouth ROIs')
    parser.add_argument('--crop-height', default=96, type=int, help='the height of mouth ROIs')
    parser.add_argument('--start-idx', default=48, type=int, help='the start of landmark index')
    parser.add_argument('--stop-idx', default=68, type=int, help='the end of landmark index')
    parser.add_argument('--window-margin', default=12, type=int, help='window margin for smoothed_landmarks')
    # -- convert to gray scale
    parser.add_argument('--convert-gray', default=False, action='store_true', help='convert2grayscale')
    # -- test set only
    parser.add_argument('--testset-only', default=False, action='store_true', help='process testing set only')

    args = parser.parse_args()
    return args

args = load_args()

# -- mean face utils
STD_SIZE = (256, 256) #标准图像大小，用于仿射变换
mean_face_landmarks = np.load(args.mean_face) #加载平均脸部landmark（从npy文件），用于对齐脸部
stablePntsIDs = [33, 36, 39, 42, 45] #稳定点ID（鼻子和眼睛点），用于相似性变换对齐


def crop_patch( video_pathname, landmarks): #从视频中裁剪嘴部patch

    """选出指定说话人（person_id)的 landmarks.
    确保只处理目标人脸，避免混淆
    """

    frame_idx = 0     #参数：视频路径和landmarks列表
    frame_gen = read_video(video_pathname)  #使用read_video生成器读取视频帧（RGB格式）
    while True:
        try:
            frame = frame_gen.__next__() ## -- BGR
        except StopIteration:
            break
        if frame_idx == 0:
            # 初始化队列q_frame和q_landmarks(deque),用于滑动窗口平滑（大小为args.window_margin=12)
            q_frame, q_landmarks = deque(), deque()
            sequence = []
        #添加当前帧和landmarks到队列
        """
        用 deque（队列）存最近的 12 帧（window_margin）landmarks 和帧图像。
        当队列满时，计算这些帧 landmarks 的平均（smoothed_landmarks），作为当前帧的“平滑版” landmarks。
        为什么？真实视频中，landmarks 可能抖动（由于光线、噪声或检测误差），平均一下就像“去抖”，让点位更稳定。
        意义：避免嘴巴 ROI 裁剪时抖来抖去，输出视频更平滑，模型训练时更容易学到嘴巴动作模式。
        """
        q_landmarks.append(landmarks[frame_idx])
        q_frame.append(frame)
        if len(q_frame) == args.window_margin: #当队列满时：计算平滑landmarks（平均），弹出最早的帧和landmarks。
            smoothed_landmarks = np.mean(q_landmarks, axis=0)
            cur_landmarks = q_landmarks.popleft()
            cur_frame = q_frame.popleft()
            # 用warp_img进行仿射变换：基于稳定点对齐到平均脸
            """ 
            用稳定点（stablePntsIDs：鼻子和眼睛点）计算变换矩阵，把当前平滑 landmarks 对齐到“平均脸”（mean_face_landmarks）。
            然后变换整张帧图像和 landmarks 到标准大小 (256x256)。
            为什么？不同视频的脸角度、位置、大小不一样，对齐后所有脸都“正面朝上、居中”，嘴巴位置标准化。
            意义：统一输入格式，让唇读模型不用纠结脸的旋转或缩放，只关注嘴巴形状变化，提高准确率。
            """

            trans_frame, trans = warp_img( smoothed_landmarks[stablePntsIDs, :],
                                           mean_face_landmarks[stablePntsIDs, :],
                                           cur_frame,
                                           STD_SIZE)
            #用apply_transform变换landmarks
            trans_landmarks = trans(cur_landmarks)
            #裁剪嘴部区域（基于strat_idx到stop_idx的landmarsk，高度/宽度一半作为边距）
            """
            用对齐后的 landmarks（只取嘴巴部分：start_idx=48 到 stop_idx=68）计算嘴巴中心。
            围绕中心裁剪固定大小的方块（crop_height/2 和 crop_width/2 作为半径，通常 48x48）。
            为什么？整个脸太大，模型只需嘴巴；加上边界检查，避免裁剪超出图像。
            意义：缩小数据量，聚焦关键区域（嘴巴），减少噪声（如头发、背景），让模型训练更快、更准。"""
            sequence.append( cut_patch( trans_frame,
                                        trans_landmarks[args.start_idx:args.stop_idx],
                                        args.crop_height//2,
                                        args.crop_width//2,))

        if frame_idx == len(landmarks)-1:
            while q_frame:
                cur_frame = q_frame.popleft()
                # -- transform frame
                trans_frame = apply_transform( trans, cur_frame, STD_SIZE)
                # -- transform landmarks
                trans_landmarks = trans(q_landmarks.popleft())
                # -- crop mouth patch
                sequence.append( cut_patch( trans_frame,
                                            trans_landmarks[args.start_idx:args.stop_idx],
                                            args.crop_height//2,
                                            args.crop_width//2,))
            return np.array(sequence)   #形状：（帧数，H，W，3）
        frame_idx += 1
    return None


def landmarks_interpolate(landmarks):

    """这个函数插值处理未检测到landmarks的帧。
        找到有效帧索引（landmarks不为空）。
        如果没有有效帧，返回None。
        遍历有效帧间隙，使用linear_interpolate线性插值填充。
        处理开头/结尾的无效帧：用最近的有效landmarks填充。
        断言所有帧都有landmarks。
        插值就像“补帧”，让所有帧都有landmarks，避免跳帧或丢弃视频。
        让数据完整、连续，提高处理的鲁棒性
    """

    valid_frames_idx = [idx for idx, _ in enumerate(landmarks) if _ is not None]
    if not valid_frames_idx:
        return None
    for idx in range(1, len(valid_frames_idx)):
        if valid_frames_idx[idx] - valid_frames_idx[idx-1] == 1:
            continue
        else:
            landmarks = linear_interpolate(landmarks, valid_frames_idx[idx-1], valid_frames_idx[idx])
    valid_frames_idx = [idx for idx, _ in enumerate(landmarks) if _ is not None]
    # -- Corner case: keep frames at the beginning or at the end failed to be detected.
    if valid_frames_idx:
        landmarks[:valid_frames_idx[0]] = [landmarks[valid_frames_idx[0]]] * valid_frames_idx[0]
        landmarks[valid_frames_idx[-1]:] = [landmarks[valid_frames_idx[-1]]] * (len(landmarks) - valid_frames_idx[-1])
    valid_frames_idx = [idx for idx, _ in enumerate(landmarks) if _ is not None]
    assert len(valid_frames_idx) == len(landmarks), "not every frame has landmark"
    return landmarks

"""读取filename_path（CSV文件），每行是filename,person_id。
如果testset_only，只处理'test'子目录。
循环每个line：
解析filename和person_id。
打印进度。
构建视频、landmarks和输出路径。
断言文件存在。
如果输出已存在，跳过。
加载landmarks（npz文件，允许多人脸，选择person_id的）。
初始化landmarks列表，填充对应帧的facial_landmarks（如果IndexError，跳过）。
调用landmarks_interpolate预处理。
如果无效，跳过。
调用crop_patch裁剪sequence。
断言sequence不为空。
如果convert_gray，转灰度；否则，转RGB（[...,::-1]从BGR转RGB）。
保存为npz文件。"""



lines = open(args.filename_path).read().splitlines()
lines = list(filter(lambda x: 'test' == x.split('/')[-2], lines)) if args.testset_only else lines

for filename_idx, line in enumerate(lines):

    filename, person_id = line.split(',')
    print(f'idx: {filename_idx} \tProcessing.\t{filename}')

    video_pathname = os.path.join(args.video_direc, filename+'.mp4')
    landmarks_pathname = os.path.join(args.landmark_direc, filename+'.npz')
    dst_pathname = os.path.join( args.save_direc, filename+'.npz')

    assert os.path.isfile(video_pathname), f"File does not exist. Path input: {video_pathname}"
    assert os.path.isfile(landmarks_pathname), f"File does not exist. Path input: {landmarks_pathname}"

    if os.path.exists(dst_pathname):
        continue

    multi_sub_landmarks = np.load( landmarks_pathname, allow_pickle=True)['data']
    landmarks = [None] * len( multi_sub_landmarks)
    for frame_idx in range(len(landmarks)):
        try:
            landmarks[frame_idx] = multi_sub_landmarks[frame_idx][int(person_id)]['facial_landmarks']
        except IndexError:
            continue

    # -- pre-process landmarks: interpolate frames not being detected.
    preprocessed_landmarks = landmarks_interpolate(landmarks)
    if not preprocessed_landmarks:
        continue

    # -- crop
    sequence = crop_patch(video_pathname, preprocessed_landmarks)
    assert sequence is not None, "cannot crop from {}.".format(filename)

    # -- save
    data = convert_bgr2gray(sequence) if args.convert_gray else sequence[...,::-1]
    save2npz(dst_pathname, data=data)

print('Done.')
