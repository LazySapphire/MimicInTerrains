
CUDA_LAUNCH_BLOCKING=1

# export WANDB_ENTITY=hypnos_zhang-southern-university-of-science-technology-org

python scripts/replay_npz.py \
--motion_name dance1_subject2 \
# --registry_path hypnos_zhang-southern-university-of-science-technology-org/wandb-registry-G1_Motions \
# 注释registry_path则调用本地保存的文件
