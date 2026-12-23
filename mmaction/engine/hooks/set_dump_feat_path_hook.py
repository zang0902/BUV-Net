# Copyright (c) OpenMMLab. All rights reserved.
# Modifications Copyright (c) 2026 The BUV-Net Authors.
# Adapted from MMAction2 (Apache License 2.0). The modifications are licensed under
# the GNU General Public License v3.0. See LICENSE and NOTICE.
from mmengine.model import is_model_wrapper
from mmaction.registry import HOOKS
from mmengine.hooks import Hook


@HOOKS.register_module()
class SetDumpFeatPathHook(Hook):
    """Hook to set custom feature dump path for model.
    
    This hook modifies the DUMP_FEAT_PATH attribute of the model after
    initialization, allowing features to be saved to a custom location.
    
    Args:
        dump_feat_path (str): Path where features will be dumped.
    """
    
    def __init__(self, dump_feat_path: str) -> None:
        self.dump_feat_path = dump_feat_path
    
    def before_run(self, runner) -> None:
        """Set the dump feature path before running."""
        model = runner.model
        if is_model_wrapper(model):
            model = model.module
        
        # Set the custom dump path
        if hasattr(model, 'DUMP_FEAT_PATH'):
            model.DUMP_FEAT_PATH = self.dump_feat_path
            runner.logger.info(f'Set DUMP_FEAT_PATH to: {self.dump_feat_path}')
