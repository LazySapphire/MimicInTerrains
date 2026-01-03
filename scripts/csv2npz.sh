

python scripts/csv_to_npz.py \
--input_file /home/hypnos/dataset/LAFAN1-G1/csv/walk1_subject1.csv \
--input_fps 30 \
--output_name walk1_subject1 \
--headless

# python scripts/csv_to_npz.py \
# --input_path dataset/LAFAN1-G1 \
# --input_name fallAndGetUp3_subject1 \
# --input_fps 30 \
# --output_path dataset/ref_motion \
# --headless  # 要保存到wandb还是加上headless比较好
