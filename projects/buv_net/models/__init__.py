# Copyright (c) 2026 The BUV-Net Authors.
# Licensed under the GNU General Public License v3.0. See LICENSE and NOTICE.
from .fusion_layer import FusionModel, ImprovedFusionModel, CvaFusionModel, build_from_cfg

__all__ = [
    'FusionModel',
    'ImprovedFusionModel',
    'CvaFusionModel',
    'build_from_cfg',  # If export is needed
    'model_registry',
]

# Define model registry
model_registry = {
    'FusionModel': FusionModel,
    'ImprovedFusionModel': ImprovedFusionModel,
    'CVAFusionModel': CvaFusionModel,
}
