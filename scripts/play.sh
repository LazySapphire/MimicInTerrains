variable HYDRA_FULL_ERROR=1

push_override=""
for arg in "$@"; do
    if [ "$arg" = "--no_push" ]; then
        push_override="events.push_robot=null"
    fi
done

# # * play Flat

# python scripts/rsl_rl/play.py \
# --task=Tracking-Flat-G1-Wo-State-Estimation-v0 \
# --num_envs=2 \
# --load_run 2026-02-09_22-13-44_depth \
# --motion_type dance \
# --depth_video \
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
--load_run 2026-02-11_15-30-45_depth_dance_rsm \
--motion_type dance \
--motion_start 100 \
--motion_length 10000 \
${push_override:+$push_override} \
--depth_video \
--video_length 6000 \
# --checkpoint model_0.pt \
