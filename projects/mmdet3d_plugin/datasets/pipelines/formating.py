
# Copyright (c) OpenMMLab. All rights reserved.
import numpy as np
from mmcv.parallel import DataContainer as DC

from mmdet3d.core.bbox import BaseInstance3DBoxes
from mmdet3d.core.points import BasePoints
from mmdet.datasets.builder import PIPELINES
from mmdet.datasets.pipelines import to_tensor
from mmdet3d.datasets.pipelines import DefaultFormatBundle3D

from ...kitscenes_loading import DeferredJpegs, is_deferred

@PIPELINES.register_module()
class CustomDefaultFormatBundle3D(DefaultFormatBundle3D):
    """Default formatting bundle.
    It simplifies the pipeline of formatting common fields for voxels,
    including "proposals", "gt_bboxes", "gt_labels", "gt_masks" and
    "gt_semantic_seg".
    These fields are formatted as follows.
    - img: (1)transpose, (2)to tensor, (3)to DataContainer (stack=True)
    - proposals: (1)to tensor, (2)to DataContainer
    - gt_bboxes: (1)to tensor, (2)to DataContainer
    - gt_bboxes_ignore: (1)to tensor, (2)to DataContainer
    - gt_labels: (1)to tensor, (2)to DataContainer
    """

    def __call__(self, results):
        """Call function to transform and format common fields in results.
        Args:
            results (dict): Result dict contains the data to convert.
        Returns:
            dict: The result dict contains the data that is formatted with
                default bundle.
        """
        # Format 3D data
        results = super(CustomDefaultFormatBundle3D, self).__call__(results)
        results['gt_map_masks'] = DC(
            to_tensor(results['gt_map_masks']), stack=True)

        return results


@PIPELINES.register_module()
class MultiViewFormatBundle3D(DefaultFormatBundle3D):
    """``DefaultFormatBundle3D`` that also passes deferred JPEGs (``img_decoder`` ``"dali"``/``"gpu"``) on.

    Decoded images are formatted as by ``DefaultFormatBundle3D`` ((N, C, H, W) tensor, ``stack=True``); deferred
    ones become ``DC(DeferredJpegs, cpu_only=True)``, which the detector decodes into the same tensor on its device
    (``decode_deferred_images`` at the start of ``forward``).
    """

    supports_deferred_images = True

    def __call__(self, results):
        img = results.get('img')
        if not is_deferred(img):
            return super().__call__(results)
        results.pop('img')
        results = super().__call__(results)
        results['img'] = DC(DeferredJpegs(img), cpu_only=True)
        return results
