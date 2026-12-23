# Score-level fusion baseline. SCORE_DIR contains test.pkl and/or external_val.pkl:
# per-video predictions written by tools/test.py --dump, in the order of the label file.
python projects/buv_net/views_fusion.py \
    --mode post_fusion --model softmax_score \
    --score_path "${SCORE_DIR:?Set SCORE_DIR to the directory with the prediction files}"
