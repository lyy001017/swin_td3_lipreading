import os
import csv
import cv2
import dlib
import pickle
import numpy as np
from tqdm import tqdm

# ================== 配置区：根据你的实际环境修改 ==================

# 1) LRW 视频根目录（确保 ABOUT/test/ABOUT_00001.mp4 在这个下面）
LRW_VIDEO_ROOT = "/Users/lyy/Downloads/Lipreading_using_Temporal_Convolutional_Networks-master/datasets/LRW"

# 2) 你的 lrw500_detected_face.csv 路径
CSV_PATH = "/Users/lyy/Downloads/Lipreading_using_Temporal_Convolutional_Networks-master/preprocessing/lrw500_detected_face.csv"

# 3) 准备存放 landmarks 的根目录（脚本会在里面按类名/子目录自动建文件夹）
LANDMARK_ROOT = "/Users/lyy/Downloads/Lipreading_using_Temporal_Convolutional_Networks-master/landmarks"

# 4) dlib 68 点人脸关键点模型路径
THIS_DIR = os.path.dirname(os.path.abspath(__file__))

DLIB_MODEL_PATH = os.path.join(THIS_DIR, "shape_predictor_68_face_landmarks_GTX.dat")


# ================================================================


# 初始化 dlib 的人脸检测器和关键点预测器
detector = dlib.get_frontal_face_detector()
predictor = dlib.shape_predictor(DLIB_MODEL_PATH)


def extract_landmarks_for_video(video_path):
    """
    对单个视频提取逐帧 68 点 landmarks。

    返回：
        landmarks_seq: List[np.ndarray 或 None]
        - 长度 = 帧数
        - 每个有效帧: shape = (68, 2)，类型 float32
        - 检测不到人脸的帧: None
    """
    cap = cv2.VideoCapture(video_path)
    landmarks_seq = []

    if not cap.isOpened():
        print(f"[WARN] Cannot open video: {video_path}")
        return None

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        # LRW 是彩色视频，这里先转灰度，便于 dlib 检测
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

        faces = detector(gray, 1)

        if len(faces) == 0:
            # 当前帧没有检测到人脸，用 None 占位，后续在 dataloader 里会做插值填充
            landmarks_seq.append(None)
            continue

        # 选一个人脸（一般选面积最大的框，避免误检）
        face = max(faces, key=lambda r: r.width() * r.height())

        # 68 点预测
        shape = predictor(gray, face)
        pts = np.array([[pt.x, pt.y] for pt in shape.parts()], dtype=np.float32)  # (68, 2)

        landmarks_seq.append(pts)

    cap.release()
    return landmarks_seq


def main():
    # 确保根目录存在
    os.makedirs(LANDMARK_ROOT, exist_ok=True)

    # 你提供的 csv 没有表头，第一列是 "ABOUT/test/ABOUT_00001"
    with open(CSV_PATH, "r", newline="") as f:
        reader = csv.reader(f)

        for row in tqdm(reader, desc="Generating landmarks"):
            if not row:
                continue

            # row[0] 形如 "ABOUT/test/ABOUT_00001"
            rel_id = row[0].strip()

            # 构造视频路径：
            #   <LRW_VIDEO_ROOT>/ABOUT/test/ABOUT_00001.mp4
            video_path = os.path.join(LRW_VIDEO_ROOT, rel_id + ".mp4")

            # 构造 landmarks 输出路径：
            #   <LANDMARK_ROOT>/ABOUT/test/ABOUT_00001.pkl
            lm_path = os.path.join(LANDMARK_ROOT, rel_id + ".pkl")

            # 已存在就跳过，方便你中断后继续
            if os.path.exists(lm_path):
                continue

            if not os.path.exists(video_path):
                print(f"[WARN] Video not found: {video_path}")
                continue

            # 确保中间子目录存在
            os.makedirs(os.path.dirname(lm_path), exist_ok=True)

            # 提取当前视频的 landmarks
            landmarks_seq = extract_landmarks_for_video(video_path)
            if landmarks_seq is None:
                print(f"[WARN] Failed to process: {video_path}")
                continue

            # 保存成 pkl：List[np.ndarray 或 None]
            with open(lm_path, "wb") as fw:
                pickle.dump(landmarks_seq, fw, protocol=pickle.HIGHEST_PROTOCOL)


if __name__ == "__main__":
    main()