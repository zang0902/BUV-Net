# Copyright (c) OpenMMLab. All rights reserved.
# Modifications Copyright (c) 2026 The BUV-Net Authors.
# Adapted from MMAction2 (Apache License 2.0). The modifications are licensed under
# the GNU General Public License v3.0. See LICENSE and NOTICE.
import torch
from torch import Tensor
from typing import Dict, Optional, Tuple, Union,Sequence
from mmaction.registry import MODELS
from mmaction.utils import OptSampleList
from .base import BaseRecognizer

from mmengine.optim import OptimWrapper
from mmaction.utils import (ConfigType, ForwardResults, OptConfigType,
                            OptSampleList, SampleList)
from mmengine.model import BaseModel, merge_dict
import torch.nn as nn
@MODELS.register_module()
class Recognizer3D_Keyframe(BaseRecognizer):
    """3D recognizer model framework."""
    
    # def train_step(self, data: Union[dict, tuple, list],
    #                optim_wrapper: OptimWrapper) -> Dict[str, torch.Tensor]:
    #     """Implements the default model training process including
    #     preprocessing, model forward propagation, loss calculation,
    #     optimization, and back-propagation.

    #     During non-distributed training. If subclasses do not override the
    #     :meth:`train_step`, :class:`EpochBasedTrainLoop` or
    #     :class:`IterBasedTrainLoop` will call this method to update model
    #     parameters. The default parameter update process is as follows:

    #     1. Calls ``self.data_processor(data, training=False)`` to collect
    #        batch_inputs and corresponding data_samples(labels).
    #     2. Calls ``self(batch_inputs, data_samples, mode='loss')`` to get raw
    #        loss
    #     3. Calls ``self.parse_losses`` to get ``parsed_losses`` tensor used to
    #        backward and dict of loss tensor used to log messages.
    #     4. Calls ``optim_wrapper.update_params(loss)`` to update model.

    #     Args:
    #         data (dict or tuple or list): Data sampled from dataset.
    #         optim_wrapper (OptimWrapper): OptimWrapper instance
    #             used to update model parameters.

    #     Returns:
    #         Dict[str, torch.Tensor]: A ``dict`` of tensor for logging.
    #     """
    #     # Enable automatic mixed precision training context.
    #     with optim_wrapper.optim_context(self):
    #         data = self.data_preprocessor(data, True)
    #         print('data ********sssssssss*')
    #         losses = self._run_forward(data, mode='loss')  # type: ignore
    #     parsed_losses, log_vars = self.parse_losses(losses)  # type: ignore
    #     optim_wrapper.update_params(parsed_losses)
    #     return log_vars
    
    def loss(self, inputs: torch.Tensor, 
             key_frame_inputs: torch.Tensor,
             origin_shape: Sequence[int],
             data_samples: SampleList,
             **kwargs) -> dict:
        """Calculate losses from a batch of inputs and data samples.

        Args:
            inputs (torch.Tensor): Raw Inputs of the recognizer.
                These should usually be mean centered and std scaled.
            data_samples (List[``ActionDataSample``]): The batch
                data samples. It usually includes information such
                as ``gt_label``.

        Returns:
            dict: A dictionary of loss components.
        """
        feats, loss_kwargs = \
            self.extract_feat(inputs,
                              data_samples=data_samples)

        # loss_aux will be a empty dict if `self.with_neck` is False.
        loss_aux = loss_kwargs.get('loss_aux', dict())
        # self.embed_dim = 768
        # self.embed_num = 32
        # self.attn = nn.MultiheadAttention(embed_dim=self.embed_dim, num_heads=16).to(feats.device)
        # self.keyframe_embedding = nn.Parameter(torch.zeros(1, self.embed_num, self.embed_dim)).to(feats.device)
        # print(feats.shape, 'feats')
        # feats shape  32,768
        # print("hahahaha",key_frame_inputs.shape,feats.shape)
        all_feat_with_key_frame_inputs = []
        for i in range(key_frame_inputs.shape[0]):
            current_feats = feats[i]
            current_data =  key_frame_inputs[i]
            current_nopadding_index = origin_shape[i]
            current_keyframe_data = torch.mean(current_data[:current_nopadding_index], dim=0)
            # print(current_keyframe_data.shape ,'ccccccccc')
            # current_keyframe_data = self.attn(current_data[:current_nopadding_index], 
            #                                   current_data[:current_nopadding_index], 
            #                                   current_data[:current_nopadding_index], 
            #                                 need_weights=False)[0]
            # print(current_keyframe_data.shape ,'dddddddddddd')
            all_feat_with_key_frame_inputs.append(current_feats+current_keyframe_data)
        all_feat_with_key_frame_inputs = torch.stack(all_feat_with_key_frame_inputs)
        # print(all_feat_with_key_frame_inputs.shape, feats.shape,'feat all feat ')
        # loss_cls = self.cls_head.loss([feats, key_frame_inputs], data_samples, **loss_kwargs)
        loss_cls = self.cls_head.loss(all_feat_with_key_frame_inputs, data_samples, **loss_kwargs)
        losses = merge_dict(loss_cls, loss_aux)
        return losses

    def predict(self, inputs: torch.Tensor, 
                key_frame_inputs: torch.Tensor,
                origin_shape: Sequence[int],
                data_samples: SampleList,
                **kwargs) -> SampleList:
        """Predict results from a batch of inputs and data samples with post-
        processing.

        Args:
            inputs (torch.Tensor): Raw Inputs of the recognizer.
                These should usually be mean centered and std scaled.
            data_samples (List[``ActionDataSample``]): The batch
                data samples. It usually includes information such
                as ``gt_label``.

        Returns:
            List[``ActionDataSample``]: Return the recognition results.
            The returns value is ``ActionDataSample``, which usually contains
            ``pred_scores``. And the ``pred_scores`` usually contains
            following keys.

                - item (torch.Tensor): Classification scores, has a shape
                    (num_classes, )
        """
        # print(inputs.shape,'input ')
        feats, predict_kwargs = self.extract_feat(inputs, test_mode=True)
        # print(feats.shape,  key_frame_inputs.shape,'xxxxxxxxxxxxxaaaaaaaax',len(origin_shape))
        if feats.shape[0] != key_frame_inputs.shape[0]:
            n = feats.shape[0] // key_frame_inputs.shape[0]
            key_frame_inputs = key_frame_inputs.repeat(feats.shape[0] // key_frame_inputs.shape[0], 1, 1)
            # origin_shape = origin_shape* feats.shape[0] // key_frame_inputs.shape[0])
            
            origin_shape = [item for _ in range(n) for item in origin_shape]
        # print(feats.shape,  key_frame_inputs.shape,'xxxxxxxxxxxxxx',len(origin_shape))
        all_feat_with_key_frame_inputs = []
        for i in range(key_frame_inputs.shape[0]):
            current_feats = feats[i]
            current_data =  key_frame_inputs[i]
            # print(current_feats.shape, current_data.shape, origin_shape[i])
            current_nopadding_index = origin_shape[i]
            current_keyframe_data = torch.mean(current_data[:current_nopadding_index], dim=0)
            # print(current_feats.shape, current_keyframe_data.shape)
            all_feat_with_key_frame_inputs.append(current_feats+current_keyframe_data)


        all_feat_with_key_frame_inputs = torch.stack(all_feat_with_key_frame_inputs)
        predictions = self.cls_head.predict(all_feat_with_key_frame_inputs,
                                            data_samples,
                                            **predict_kwargs)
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
            data_samples (List[``ActionDataSample], optional): The
                annotation data of every samples. Defaults to None.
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
            return self.predict(inputs, key_frame_inputs, origin_shape, data_samples, **kwargs)
        elif mode == 'loss':
            # print(key_frame_inputs.shape,'key_frame_inputs: torch.Tensor,') # [32, 32, 768]
            # print("lossssssssssssssssssssss")
            # return self.loss(inputs, key_frame_inputs, data_samples, **kwargs)
            # print(key_frame_inputs.shape, origin_shape,len(origin_shape))
            return self.loss(inputs, key_frame_inputs, origin_shape, data_samples, **kwargs)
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

        # Record the kwargs required by `loss` and `predict`
        loss_predict_kwargs = dict()
        # print("xxxxxxxxxxxxxxxxxxxxxxxxx")
        num_segs = inputs.shape[1]
        # [N, num_crops, C, T, H, W] ->
        # [N * num_crops, C, T, H, W]
        # `num_crops` is calculated by:
        #   1) `twice_sample` in `SampleFrames`
        #   2) `num_sample_positions` in `DenseSampleFrames`
        #   3) `ThreeCrop/TenCrop` in `test_pipeline`
        #   4) `num_clips` in `SampleFrames` or its subclass if `clip_len != 1`
        inputs = inputs.view((-1, ) + inputs.shape[2:])

        # Check settings of test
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
                    # recursively traverse feats until it's a tensor,
                    # then concat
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
            # print("no test mode")
            # Return features extracted through backbone
            # print(inputs.shape)
            x = self.backbone(inputs)
            # print("this is x  :",x.shape,)
            if stage == 'backbone':
                return x, loss_predict_kwargs

            loss_aux = dict()
            if self.with_neck:
                x, loss_aux = self.neck(x, data_samples=data_samples)

            # Return features extracted through neck
            loss_predict_kwargs['loss_aux'] = loss_aux
            if stage == 'neck':
                return x, loss_predict_kwargs

            # Return raw logits through head.
            # print("this is x  :",x.shape, )
            if self.with_cls_head and stage == 'head':
                x = self.cls_head(x, **loss_predict_kwargs)
                return x, loss_predict_kwargs
