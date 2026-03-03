

export PYTHONUNBUFFERED=1

# # * Flat 平面地形 预训练
# python scripts/rsl_rl/train.py \
# --task=Tracking-Flat-G1-Wo-State-Estimation-v0 \
# --logger tensorboard \
# --run_name Flat \
# --num_envs 4096 \
# --motion_type dance \
# --vision_type heightmap \
# --headless \
# # --device cpu

# ? # vision_type: [depth, heightmap]


# # * Rough 复杂地形 直接训练
# python scripts/rsl_rl/train.py \
# --task=Tracking-Rough-G1-Wo-State-Estimation-v0 \
# --logger tensorboard \
# --run_name Rough \
# --num_envs 4096 \
# --motion_type dance \
# --headless \
# # --depth_video \


# * Rough 复杂地形 基于平地模型 继续训练
python scripts/rsl_rl/train.py \
--task=Tracking-Rough-G1-Wo-State-Estimation-v0 \
--logger tensorboard \
--run_name Rough \
--resume True \
--log_path g1_flat \
--load_run 2026-02-28_00-24-19_heightmap --vision_type heightmap \
--motion_type dance \
--checkpoint model_25000.pt \
--num_envs 4096 \
--headless 

# 训练, 0303(1)
