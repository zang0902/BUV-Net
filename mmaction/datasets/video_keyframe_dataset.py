# Copyright (c) OpenMMLab. All rights reserved.
# Modifications Copyright (c) 2026 The BUV-Net Authors.
# Adapted from MMAction2 (Apache License 2.0). The modifications are licensed under
# the GNU General Public License v3.0. See LICENSE and NOTICE.
# BUV Net Experimental Code - Video Dataset with Keyframe Features
import os.path as osp

from .base import BaseDataset
# from .builder import DATASETS
from mmaction.registry import DATASETS
import copy
import torch
import numpy as np
from .video_dataset import VideoDataset
from typing import Any, Callable, List, Optional, Sequence, Tuple, Union

@DATASETS.register_module()
class VideoKeyframeDataset(VideoDataset):
    """Video with keyframe dataset for Breast Classification.

    The dataset loads raw videos and apply specified transforms to return a
    dict containing the frame tensors and other information.

    The keyframe features will be loaded simultaneously.

    The ann_file is a text file with multiple lines, and each line indicates
    a sample video with the filepath and label, which are split with a
    whitespace. Example of a annotation file:

    .. code-block:: txt

        some/path/000.mp4 1
        some/path/001.mp4 1
        some/path/002.mp4 2
        some/path/003.mp4 2
        some/path/004.mp4 3
        some/path/005.mp4 3


    Args:
        ann_file (str): Path to the annotation file.
        pipeline (list[dict | callable]): A sequence of data transforms.
        start_index (int): Specify a start index for frames in consideration of
            different filename format. However, when taking videos as input,
            it should be set to 0, since frames loaded from videos count
            from 0. Default: 0.
        **kwargs: Keyword arguments for ``BaseDataset``.
    """

    def __init__(self, ann_file, pipeline, start_index=0, keyframe_root=None, **kwargs):
        super().__init__(ann_file, pipeline, start_index=start_index, **kwargs)
        self.keyframe_root = keyframe_root

    def prepare_data(self, idx) -> Any:
        """Get data processed by ``self.pipeline``.

        Args:
            idx (int): The index of ``data_info``.

        Returns:
            Any: Depends on ``self.pipeline``.
        """
        data_info = self.get_data_info(idx)
        if self.keyframe_root is not None:
            ########################################################################################
            filename = data_info['filename']
            npy_name = filename.split("/")[-1].split('.')[0]+'.npy'
            # file_npy = np.load(osp.join(self.keyframe_root, npy_name))
            file_npy = np.load(osp.join(self.keyframe_root, npy_name))
            # print("origin file shape",file_npy.shape)
            origin_shape = file_npy.shape[0]
            file_npy = file_npy[:,0,:]
            # print(file_npy.shape)
            file_npy = np.pad(file_npy, ((0, 32-file_npy.shape[0]), (0, 0)), 'constant', constant_values=0)
            ########################################################################################

        # prepare tensor in getitem
        # If HVU, type(results['label']) is dict
        if self.multi_class and isinstance(data_info['label'], list):
            onehot = torch.zeros(self.num_classes)
            onehot[data_info['label']] = 1.
            data_info['label'] = onehot

        if self.keyframe_root is not None:
            #################################
            data_info = self.pipeline(data_info)
            # print(data_info['inputs'].shape)
            # print(data_info.keys(),data_info['inputs'].shape, file_npy.shape, )
            data_info.update({'file_npy': file_npy})
            data_info.update({'npy_name':npy_name})
            data_info.update({'origin_shape': origin_shape})
            # print(data_info.keys(),data_info['inputs'].shape, file_npy.shape, "back")
            # data_info['inputs'] = [data_info['inputs'],file_npy]
            # print(data_info['inputs'][0].shape, data_info['inputs'][1].shape,'two ')
            return data_info
            #################################

        return self.pipeline(data_info)
   
    
    