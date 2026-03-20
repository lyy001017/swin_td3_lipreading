# 本地
python main_mps.py \
    --config-path configs/LRW_swin_TD3.json \
    --data-dir data \
    --annonation-direc LRW_skeleton \
    --label-path labels/500WordsSortedList.txt \
    --batch-size 24 \
    --epochs 80 \
    --workers 8\
    --training-mode swin_TD3

# 
python main_mps.py \
    --config-path /root/lipreading/mylip/configs/lrw_resnet18_dctcn_boundary.json \
    --data-dir /root/lipreading/mylip/data \
    --annonation-direc /root/lipreading/mylip/LRW_skeleton \
    --label-path /root/lipreading/mylip/labels/500WordsSortedList.txt \
    --batch-size 48 \
    --epochs 80 \
    --workers 10 \
    --training-mode swin_apat

python main_mps.py \
    --config-path configs/LRW_swin_TD3.json \
    --data-dir data \
    --annonation-direc LRW_skeleton \
    --label-path labels/500WordsSortedList.txt \
    --batch-size 64 \
    --epochs 120 \
    --workers 14 \
    --training-mode swin_TD3Net_boundary

python main_mps.py \
  --config-path  configs/LRW_swin_dctcn.json\
  --model-path  train_logs/swin_dctcn/2025-12-12T14:14:51/ckpt.best.pth \
  --data-dir data \
  --annonation-direc LRW_skeleton \
  --label-path labels/500WordsSortedList.txt \
  --init-epoch  0 \
  --test

python main_mps.py \
  --config-path  configs/LRW_swin_TD3.json \
  --model-path  train_logs/swin_TD3Net/2025-12-19T16:02:28/ckpt.best.pth \
  --data-dir data \
  --annonation-direc LRW_skeleton \
  --label-path labels/500WordsSortedList.txt \
  --init-epoch  0 \
  --test
#查看显卡使用率
watch -n 1 nvidia-smi

Put chekpoints and log files here.
