from __future__ import annotations

import torch


def split_model_outputs(outputs):
    """Compatibility helper for models that may return tuples.

    这个重建项目当前只保留单输出模型，
    但保留该函数是为了让 TTA 和评估接口更稳定。
    """
    if isinstance(outputs, (list, tuple)):
        if len(outputs) == 0:
            raise ValueError("Model returned an empty list/tuple.")
        return outputs[0], None, None
    return outputs, None, None