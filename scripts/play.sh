variable HYDRA_FULL_ERROR=1

python scripts/rsl_rl/play.py \
--task=Tracking-Flat-G1-Wo-State-Estimation-v0 \
--num_envs=5 \
--load_run 2025-12-16_22-11-50_rnd_imu_bias \
--checkpoint model_30000.pt
# --wandb_path={wandb-run-path} \

