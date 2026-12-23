CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}" python projects/buv_net/views_fusion.py \
    --mode test --model cva_fusion --view_type partial_view \
    --lr 0.0003 --batch_size 2048 --num_epochs 100 --val_interval 1 \
    --loss_type balanced_softmax \
    --warmup_steps 75 --warmup_start_lr 0.00001 --warmup_end_lr=0.0003 --cosine_eta_min=0.00001  \
    --checkpoint_path "${CHECKPOINT:?Set CHECKPOINT to the trained fusion weights}"
