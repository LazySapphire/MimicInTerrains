variable HYDRA_FULL_ERROR=1

# # * play Flat

# python scripts/rsl_rl/play.py \
# --task=Tracking-Flat-G1-Wo-State-Estimation-v0 \
# --num_envs=2 \
# --load_run 2026-01-19_18-17-44_zero_pre \
# # --checkpoint model_5000.pt


# * play Flat in Rough

python scripts/rsl_rl/play.py \
--task=Tracking-Rough-G1-Wo-State-Estimation-v0 \
--num_envs=3 \
--log_path g1_flat \
--load_run 2026-01-19_18-17-44_zero_pre \
# --checkpoint model_30000.pt


# # * play Rough

# python scripts/rsl_rl/play.py \
# --task=Tracking-Rough-G1-Wo-State-Estimation-v0 \
# --num_envs=3 \
# --load_run 2026-01-19_18-17-44_Flat \
# # --checkpoint model_30000.pt

