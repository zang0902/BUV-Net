# Copyright (c) 2026 The BUV-Net Authors.
# Licensed under the GNU General Public License v3.0. See LICENSE and NOTICE.
"""Load the YAML configs of the cross-view aggregation stage."""
import os

import yaml

# Dataset roots used in configs/data/*.yaml; override them with environment variables.
DEFAULT_ROOTS = {
    'BUVNET_DATA_ROOT': 'data/buv_net',
    'BUSV_DATA_ROOT': 'data/busv',
}


def load_config(path):
    """Read a YAML file and replace ``${BUVNET_DATA_ROOT}`` and ``${BUSV_DATA_ROOT}``."""
    with open(path, encoding='utf-8') as f:
        text = f.read()
    for name, default in DEFAULT_ROOTS.items():
        text = text.replace('${' + name + '}', os.environ.get(name, default))
    return yaml.safe_load(text)
