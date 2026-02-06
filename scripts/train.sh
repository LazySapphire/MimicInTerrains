

export PYTHONUNBUFFERED=1

DEPTH_VIDEO=0
DEPTH_VIDEO_ARGS=""
if [ "$DEPTH_VIDEO" -eq 1 ]; then
    DEPTH_VIDEO_ARGS="--depth_video"
fi

# # * Flat 平面地形 预训练
# python scripts/rsl_rl/train.py \
# --task=Tracking-Flat-G1-Wo-State-Estimation-v0 \
# --logger tensorboard \
# --run_name Flat \
# --num_envs 4096 \
# --motion_type dance \
# --headless \
# # --device cpu


# * Rough 复杂地形 直接训练
python scripts/rsl_rl/train.py \
--task=Tracking-Rough-G1-Wo-State-Estimation-v0 \
--logger tensorboard \
--run_name Rough \
--num_envs 1 \
--motion_type dance \
--headless \
--depth_video

# $DEPTH_VIDEO_ARGS


# # * Rough 复杂地形 基于平地模型 继续训练
# python scripts/rsl_rl/train.py \
# --task=Tracking-Rough-G1-Wo-State-Estimation-v0 \
# --logger tensorboard \
# --run_name Rough \
# --resume True \
# --log_path g1_flat \
# --load_run 2026-01-22_22-40-44_dance_pre \
# --motion_type dance \
# --checkpoint model_30000.pt \
# --num_envs 4096 \
# --headless 
