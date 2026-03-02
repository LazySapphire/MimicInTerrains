variable HYDRA_FULL_ERROR=1

# * play Flat

# python scripts/rsl_rl/play.py \
# --task=Tracking-Flat-G1-Wo-State-Estimation-v0 \
# --num_envs=2 \
# --load_run 2026-02-28_00-23-41_depth --vision_type depth \
# --motion_type dance \
# --motion_start 100 \
# --motion_length 10000 \
# --no_push \
# --depth_video \
# --checkpoint model_25000.pt


# * play Flat in Rough

# python scripts/rsl_rl/play.py \
# --task=Tracking-Play-G1-Wo-State-Estimation-v0 \
# --num_envs=3 \
# --log_path g1_flat \
# --load_run 2026-01-19_18-17-44_zero_pre \
# # --checkpoint model_30000.pt


# # * play Rough

python scripts/rsl_rl/play.py \
--task=Tracking-Play-G1-Wo-State-Estimation-v0 \
--num_envs=2 \
--load_run 2026-03-02_00-44-30_Rough --vision_type heightmap \
--motion_type dance \
--motion_start 100 \
--motion_length 10000 \
--no_push \
--checkpoint model_30000.pt \
# --depth_video \
# --video_length 6000 \
# --checkpoint model_0.pt \
