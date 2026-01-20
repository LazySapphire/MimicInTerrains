variable HYDRA_FULL_ERROR=1

# # * Flat

# python scripts/rsl_rl/play.py \
# --task=Tracking-Flat-G1-Wo-State-Estimation-v0 \
# --num_envs=2 \
# --load_run 2026-01-19_18-17-44_Flat \
# # --checkpoint model_5000.pt


# * Rough

python scripts/rsl_rl/play.py \
--task=Tracking-Rough-G1-Wo-State-Estimation-v0 \
--num_envs=3 \
--load_run 2026-01-19_18-17-44_Flat \
# --checkpoint model_30000.pt

