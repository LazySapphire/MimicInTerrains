

# # * Flat 平面地形 预训练
# python scripts/rsl_rl/train.py \
# --task=Tracking-Flat-G1-Wo-State-Estimation-v0 \
# --logger tensorboard \
# --log_project_name proj_test_g1 \
# --run_name Flat \
# --num_envs 4096 \
# --headless 

# # # * Rough 复杂地形 直接训练
# python scripts/rsl_rl/train.py \
# --task=Tracking-Rough-G1-Wo-State-Estimation-v0 \
# --logger tensorboard \
# --log_project_name proj_test_g1 \
# --run_name Rough \
# --num_envs 4096 \
# --headless 


# # * Rough 复杂地形 基于平地模型 继续训练
python scripts/rsl_rl/train.py \
--task=Tracking-Rough-G1-Wo-State-Estimation-v0 \
--logger tensorboard \
--log_project_name proj_test_g1 \
--run_name Rough \
--resume True \
--log_path g1_flat \
--load_run 2026-01-19_18-17-44_zero_pre \
--checkpoint model_30000.pt \
--num_envs 4096 \
--headless 

