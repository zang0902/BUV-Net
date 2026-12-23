# Copyright (c) OpenMMLab. All rights reserved.
# Modifications Copyright (c) 2026 The BUV-Net Authors.
# Adapted from MMAction2 (Apache License 2.0). The modifications are licensed under
# the GNU General Public License v3.0. See LICENSE and NOTICE.
import torch
from torch import Tensor
from typing import Dict, Optional, Tuple, Union, Sequence
from mmaction.registry import MODELS
from mmaction.utils import OptSampleList
from .base import BaseRecognizer

from mmengine.optim import OptimWrapper
from mmaction.utils import (ConfigType, ForwardResults, OptConfigType,
                            OptSampleList, SampleList)
from mmengine.model import BaseModel, merge_dict
import torch.nn as nn
import einops


@MODELS.register_module()
class Recognizer3D_Keyframe_cross_attn(BaseRecognizer):

    def __init__(self, fusion_feat_dump=False, **kwargs):
        super().__init__(**kwargs)
        """3D recognizer model framework with cross-attention fusion.

        This model uses cross-attention where video features serve as queries
        and keyframe features serve as keys and values to enable adaptive
        fusion between the two branches.
        """
        self.embed_dim = 768
        self.in_channels = 768
        self.embed_num = 32
        self.gelu = nn.GELU()
        self.cross_attn = nn.MultiheadAttention(
            embed_dim=self.embed_dim, num_heads=12, batch_first=True)
        self.ln_1 = nn.LayerNorm(self.embed_dim)
        self.ln_2 = nn.LayerNorm(self.embed_dim)
        self.keyframe_embedding = nn.Parameter(
            torch.zeros(1, self.embed_num, self.embed_dim))
        self.fc_1 = nn.Linear(
            in_features=self.embed_dim, out_features=self.in_channels)

        self.fusion_feat_dump = fusion_feat_dump
        self.DUMP_FEAT_PATH = 'work_dirs_multiview_multicenters/dump_feats_cross_attn'

    def get_key_padding_and_mask(self,
                                 x: Tensor,
                                 y,
                                 device,
                                 dtype,
                                 pad_dim=0) -> Tuple[Tensor, Tensor]:
        """Get the key padding mask for keyframe sequence.

        Args:
            x (Tensor): The keyframe features.
            y (list): Origin shape list containing actual sequence lengths.
            device: Device to place tensors on.
            dtype: Data type for tensors.
            pad_dim (int): Maximum sequence dimension. Defaults to 0.

        Returns:
            Tuple[Tensor, Tensor]: The padded features and padding mask.
        """
        import numpy as np
        key_pad_mask = []
        for item in y:
            current_line = torch.from_numpy(
                np.array([0 if i < item else 1 for i in range(32)]))
            key_pad_mask.append(current_line)
        key_pad_mask = torch.stack(key_pad_mask).to(dtype=dtype, device=device)
        return x, key_pad_mask

    def loss(self, inputs: torch.Tensor, key_frame_inputs: torch.Tensor,
             origin_shape: Sequence[int], data_samples: SampleList,
             **kwargs) -> dict:
        """Calculate losses from a batch of inputs and data samples.

        Args:
            inputs (torch.Tensor): Raw Inputs of the recognizer.
                These should usually be mean centered and std scaled.
            key_frame_inputs (torch.Tensor): Keyframe features.
            origin_shape (Sequence[int]): Actual sequence lengths for each sample.
            data_samples (List[``ActionDataSample``]): The batch
                data samples. It usually includes information such
                as ``gt_label``.

        Returns:
            dict: A dictionary of loss components.
        """
        feats, loss_kwargs = \
            self.extract_feat(inputs,
                              data_samples=data_samples)

        loss_aux = loss_kwargs.get('loss_aux', dict())

        feature, pad_mask = self.get_key_padding_and_mask(
            key_frame_inputs,
            y=origin_shape,
            dtype=feats.dtype,
            device=feats.device,
            pad_dim=self.embed_num)
        feature = self.ln_1(feature)

        video_query = feats.unsqueeze(1)
        feature, _ = self.cross_attn(
            video_query,
            feature,
            feature,
            key_padding_mask=pad_mask,
            need_weights=False)
        feature = einops.rearrange(feature, 'b n d -> b n d')
        feature = feature + self.keyframe_embedding
        feature = self.fc_1(torch.mean(feature, dim=1))

        feature = self.ln_2(feature)

        all_feat_with_key_frame_inputs = feats + feature
        loss_cls = self.cls_head.loss(all_feat_with_key_frame_inputs,
                                      data_samples, **loss_kwargs)
        losses = merge_dict(loss_cls, loss_aux)
        return losses

    def predict(self, inputs: torch.Tensor, key_frame_inputs: torch.Tensor,
                origin_shape: Sequence[int], data_samples: SampleList,
                **kwargs) -> SampleList:
        """Predict results from a batch of inputs and data samples with post-
        processing.

        Args:
            inputs (torch.Tensor): Raw Inputs of the recognizer.
                These should usually be mean centered and std scaled.
            key_frame_inputs (torch.Tensor): Keyframe features.
            origin_shape (Sequence[int]): Actual sequence lengths for each sample.
            data_samples (List[``ActionDataSample``]): The batch
                data samples. It usually includes information such
                as ``gt_label``.

        Returns:
            List[``ActionDataSample``]: Return the recognition results.
            The returns value is ``ActionDataSample``, which usually contains
            ``pred_scores``.
        """
        feats, predict_kwargs = self.extract_feat(inputs, test_mode=True)

        if feats.shape[0] != key_frame_inputs.shape[0]:
            n = feats.shape[0] // key_frame_inputs.shape[0]
            key_frame_inputs = torch.stack(
                [item for item in key_frame_inputs for _ in range(n)])
            origin_shape = [item for item in origin_shape for _ in range(n)]
        else:
            n = feats.shape[0] // key_frame_inputs.shape[0]
            key_frame_inputs = key_frame_inputs.repeat(
                feats.shape[0] // key_frame_inputs.shape[0], 1, 1)
            origin_shape = [item for _ in range(n) for item in origin_shape]

        feature, pad_mask = self.get_key_padding_and_mask(
            key_frame_inputs,
            y=origin_shape,
            dtype=feats.dtype,
            device=feats.device,
            pad_dim=self.embed_num)
        feature = self.ln_1(feature)

        video_query = feats.unsqueeze(1)
        feature, _ = self.cross_attn(
            video_query,
            feature,
            feature,
            key_padding_mask=pad_mask,
            need_weights=False)
        feature = einops.rearrange(feature, 'b n d -> b n d')
        feature = feature + self.keyframe_embedding
        feature = self.fc_1(torch.mean(feature, dim=1))

        feature = self.ln_2(feature)

        all_feat_with_key_frame_inputs = feats + feature

        if getattr(self, 'fusion_feat_dump') == True:
            save_interval = inputs.shape[1]
            save_num = all_feat_with_key_frame_inputs.shape[0] // save_interval
            for i in range(save_num):
                import os
                os.makedirs(self.DUMP_FEAT_PATH, exist_ok=True)
                torch.save(
                    all_feat_with_key_frame_inputs[i * save_interval:(i + 1) *
                                                   save_interval, :],
                    f"{self.DUMP_FEAT_PATH}/{kwargs['npy_name'][i][:-4]}.pth")

        predictions = self.cls_head.predict(all_feat_with_key_frame_inputs,
                                            data_samples, **predict_kwargs)
        return predictions

    def _forward(self,
                 inputs: torch.Tensor,
                 stage: str = 'backbone',
                 **kwargs) -> ForwardResults:
        """Network forward process. Usually includes backbone, neck and head
        forward without any post-processing.

        Args:
            inputs (torch.Tensor): Raw Inputs of the recognizer.
            stage (str): Which stage to output the features.

        Returns:
            Union[tuple, torch.Tensor]: Features from ``backbone`` or ``neck``
            or ``head`` forward.
        """
        feats, _ = self.extract_feat(inputs, stage=stage)
        return feats

    def forward(self,
                inputs: torch.Tensor,
                key_frame_inputs: torch.Tensor,
                data_samples: OptSampleList = None,
                origin_shape: Sequence[int] = None,
                mode: str = 'tensor',
                **kwargs) -> ForwardResults:
        """The unified entry for a forward process in both training and test.

        The method should accept three modes:

        - ``tensor``: Forward the whole network and return tensor or tuple of
        tensor without any post-processing, same as a common nn.Module.
        - ``predict``: Forward and return the predictions, which are fully
        processed to a list of :obj:`ActionDataSample`.
        - ``loss``: Forward and return a dict of losses according to the given
        inputs and data samples.

        Note that this method doesn't handle neither back propagation nor
        optimizer updating, which are done in the :meth:`train_step`.

        Args:
            inputs (torch.Tensor): The input tensor with shape
                (N, C, ...) in general.
            key_frame_inputs (torch.Tensor): Keyframe features.
            data_samples (List[``ActionDataSample], optional): The
                annotation data of every samples. Defaults to None.
            origin_shape (Sequence[int]): Actual sequence lengths for each sample.
            mode (str): Return what kind of value. Defaults to ``tensor``.

        Returns:
            The return type depends on ``mode``.

            - If ``mode="tensor"``, return a tensor or a tuple of tensor.
            - If ``mode="predict"``, return a list of ``ActionDataSample``.
            - If ``mode="loss"``, return a dict of tensor.
        """
        if mode == 'tensor':
            return self._forward(inputs, **kwargs)
        if mode == 'predict':
            return self.predict(inputs, key_frame_inputs, origin_shape,
                                data_samples, **kwargs)
        elif mode == 'loss':
            return self.loss(inputs, key_frame_inputs, origin_shape,
                             data_samples, **kwargs)
        else:
            raise RuntimeError(f'Invalid mode "{mode}". '
                               'Only supports loss, predict and tensor mode')

    def extract_feat(self,
                     inputs: Tensor,
                     stage: str = 'neck',
                     data_samples: OptSampleList = None,
                     test_mode: bool = False) -> tuple:
        """Extract features of different stages.

        Args:
            inputs (torch.Tensor): The input data.
            stage (str): Which stage to output the feature.
                Defaults to ``'neck'``.
            data_samples (list[:obj:`ActionDataSample`], optional): Action data
                samples, which are only needed in training. Defaults to None.
            test_mode (bool): Whether in test mode. Defaults to False.

        Returns:
                torch.Tensor: The extracted features.
                dict: A dict recording the kwargs for downstream
                    pipeline. These keys are usually included:
                    ``loss_aux``.
        """
        loss_predict_kwargs = dict()
        num_segs = inputs.shape[1]
        inputs = inputs.view((-1, ) + inputs.shape[2:])

        if test_mode:
            if self.test_cfg is not None:
                loss_predict_kwargs['fcn_test'] = self.test_cfg.get(
                    'fcn_test', False)
            if self.test_cfg is not None and self.test_cfg.get(
                    'max_testing_views', False):
                max_testing_views = self.test_cfg.get('max_testing_views')
                assert isinstance(max_testing_views, int)

                total_views = inputs.shape[0]
                assert num_segs == total_views, (
                    'max_testing_views is only compatible '
                    'with batch_size == 1')
                view_ptr = 0
                feats = []
                while view_ptr < total_views:
                    batch_imgs = inputs[view_ptr:view_ptr + max_testing_views]
                    feat = self.backbone(batch_imgs)
                    if self.with_neck:
                        feat, _ = self.neck(feat)
                    feats.append(feat)
                    view_ptr += max_testing_views

                def recursively_cat(feats):
                    out_feats = []
                    for e_idx, elem in enumerate(feats[0]):
                        batch_elem = [feat[e_idx] for feat in feats]
                        if not isinstance(elem, torch.Tensor):
                            batch_elem = recursively_cat(batch_elem)
                        else:
                            batch_elem = torch.cat(batch_elem)
                        out_feats.append(batch_elem)
                    return tuple(out_feats)

                if isinstance(feats[0], tuple):
                    x = recursively_cat(feats)
                else:
                    x = torch.cat(feats)
            else:
                x = self.backbone(inputs)
                if self.with_neck:
                    x, _ = self.neck(x)

            return x, loss_predict_kwargs
        else:
            x = self.backbone(inputs)
            if stage == 'backbone':
                return x, loss_predict_kwargs

            loss_aux = dict()
            if self.with_neck:
                x, loss_aux = self.neck(x, data_samples=data_samples)

            loss_predict_kwargs['loss_aux'] = loss_aux
            if stage == 'neck':
                return x, loss_predict_kwargs

            if self.with_cls_head and stage == 'head':
                x = self.cls_head(x, **loss_predict_kwargs)
                return x, loss_predict_kwargs
