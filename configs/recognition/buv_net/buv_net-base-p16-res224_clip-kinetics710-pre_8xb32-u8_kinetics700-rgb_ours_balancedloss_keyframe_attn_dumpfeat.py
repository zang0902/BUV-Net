# Save the fused features of one split as the input of cross-view aggregation.
# Environment variables: BUVNET_SPLIT (label file name), BUVNET_FEAT_DIR (output directory).
_base_ = ['./buv_net-base-p16-res224_clip-kinetics710-pre_8xb32-u8_kinetics700-rgb_ours_balancedloss_keyframe_attn.py']

model = dict(fusion_feat_dump=True)
test_dataloader = dict(
    dataset=dict(
        ann_file='{{$BUVNET_DATA_ROOT:data/buv_net}}/labels/{{$BUVNET_SPLIT:test}}.txt'))
custom_hooks = [
    dict(
        type='SetDumpFeatPathHook',
        dump_feat_path='{{$BUVNET_FEAT_DIR:projects/buv_net/data/feats/ours_pre_feats/test}}')
]
