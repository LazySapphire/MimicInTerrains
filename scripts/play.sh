variable HYDRA_FULL_ERROR=1

DEPTH_VIDEO=0
DEPTH_VIDEO_ARGS=""
if [ "$DEPTH_VIDEO" -eq 1 ]; then
    DEPTH_VIDEO_ARGS="--depth_video"
fi

# # * play Flat

# python scripts/rsl_rl/play.py \
# --task=Tracking-Flat-G1-Wo-State-Estimation-v0 \
# --num_envs=2 \
# --load_run 2026-01-22_22-40-44_dance_pre \
# --motion_type dance \
# # --checkpoint model_5000.pt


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
--load_run 2026-01-27_22-03-43_dance_rsm \
--motion_type dance \
--motion_start 0 \
--motion_length 10000 \
--checkpoint model_30000.pt \
$DEPTH_VIDEO_ARGS
