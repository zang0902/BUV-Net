_base_ = ['../../_base_/default_runtime.py']

# model settings
num_frames = 8
batch_size = 32
model = dict(
    type='Recognizer3D_Keyframe_attn',
    fusion_feat_dump=True,  # Enable feature dumping
    backbone=dict(
        type='UniFormerV2',
        input_resolution=224,
        patch_size=16,
        width=768,
        layers=12,
        heads=12,
        t_size=num_frames,
        dw_reduction=1.5,
        backbone_drop_path_rate=0.,
        temporal_downsample=False,
        no_lmhra=True,
        double_lmhra=True,
        return_list=[8, 9, 10, 11],
        n_layers=4,
        n_dim=768,
        n_head=12,
        mlp_factor=4.,
        drop_path_rate=0.,
        mlp_dropout=[0.5, 0.5, 0.5, 0.5],
        clip_pretrained=False,
        init_cfg=dict(
            type='Pretrained',
            checkpoint=  # noqa: E251
            'https://download.openmmlab.com/mmaction/v1.0/recognition/uniformerv2/kinetics710/uniformerv2-base-p16-res224_clip-pre_u8_kinetics710-rgb_20221219-77d34f81.pth',  # noqa: E501
            prefix='backbone.')),
    cls_head=dict(
        type='BuvNetHead',
        dropout_ratio=0.5,
        num_classes=2,
        in_channels=768,
        average_clips= 'score',
        channel_map= None,
        loss_cls=dict(type='BalancedSoftmaxLoss', freq_path='configs/recognition/buv_net/data/freq.json')),
    data_preprocessor=dict(
        type='ActionDataPreprocessor',
        mean=[114.75, 114.75, 114.75],
        std=[57.375, 57.375, 57.375],
        format_shape='NCTHW'))

# dataset settings for external validation
dataset_type = 'VideoKeyframeDataset'
data_root = '{{$BUSV_DATA_ROOT:data/busv}}/videos'
keyframe_root = '{{$BUSV_DATA_ROOT:data/busv}}/keyframes'
ann_file_test = '{{$BUSV_DATA_ROOT:data/busv}}/labels/test.txt'

file_client_args = dict(io_backend='disk')

test_pipeline = [
    dict(type='DecordInit', **file_client_args),
    dict(
        type='UniformSample', clip_len=num_frames, num_clips=4,
        test_mode=True),
    dict(type='DecordDecode'),
    dict(type='Resize', scale=(-1, 224)),
    dict(type='ThreeCrop', crop_size=224),
    dict(type='FormatShape', input_format='NCTHW'),
    dict(type='PackActionInputs', meta_keys=('img_shape', 'filename'))
]

test_dataloader = dict(
    batch_size=batch_size,
    num_workers=8,
    persistent_workers=True,
    sampler=dict(type='DefaultSampler', shuffle=False),
    dataset=dict(
        type=dataset_type,
        ann_file=ann_file_test,
        data_prefix=dict(video=data_root),
        delimiter=',',
        pipeline=test_pipeline,
        keyframe_root=keyframe_root,
        test_mode=True))

test_evaluator = dict(type='AccMetric')
test_cfg = dict(type='TestLoop')

# Optimizer settings - set to None for test-only mode
optim_wrapper = None
param_scheduler = None

default_hooks = dict(
    checkpoint=dict(interval=3, max_keep_ckpts=5), logger=dict(interval=100))

# Custom hook to set feature dump path for external validation
custom_hooks = [
    dict(type='SetDumpFeatPathHook', dump_feat_path='work_dirs/buvnet_external_val_testonly/dump_feats')
]

auto_scale_lr = dict(enable=True, base_batch_size=256)
