CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}" python projects/buv_net/views_fusion.py \
    --mode train --model cva_fusion --view_type multi_view \
    --lr 0.1 --batch_size 4096 --num_epochs 50 --val_interval 1 --val_metric f1 --optim sgd\
    --loss_type balanced_softmax \
    --warmup_ratio 0.06 --warmup_start_lr 0.00001 --warmup_end_lr=0.01 --cosine_eta_min=0.00001
