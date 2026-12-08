"""KITScenes camera images: the one place this project imports kitscenes-mmdet3d (the installed package, pinned
by tag in requirements_kitscenes.txt / docker/kitscenes/Dockerfile; docs/kitscenes.md).

The info files of kitscenes-map-converter name each camera image by (scene id, frame index, camera); the loader
``LoadMultiViewImagesFromKITScenes`` reads the JPEGs through the kitscenes API (extracted release or zips alike)
and decodes them in the dataloader workers (``img_decoder="cpu"``, the code's default) or leaves the decoding to
the detector's ``forward`` (``"dali"``/``"gpu"``), where the recorded transforms are replayed
(``decode_deferred_images``). The torch parts are imported on first use. ``source()`` says which package is used.
"""
import importlib
import os.path as osp

import kitscenes_mmdet3d as ksm
from kitscenes_mmdet3d import (  # noqa: F401
    DeferredJpeg, DeferredJpegs, UnsupportedTransformError, check_dataset, check_deferred_pipeline, check_infos,
    draw_photometric, is_deferred, iter_transforms, record_normalize, record_pad, record_photometric, record_resize,
    register_loaders, sample_image_refs)

FRAMEWORK = "mmcv1"
_loaders = importlib.import_module(f"{ksm.__name__}.{FRAMEWORK}")
LoadMultiViewImagesFromKITScenes = _loaders.LoadMultiViewImagesFromKITScenes

_LAZY = ("decode_deferred_images", "has_deferred_images")  # torch, on first use


def __getattr__(name):
    if name in _LAZY:
        return getattr(ksm, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def source():
    """``kitscenes_mmdet3d <version> from <path>`` of the package in use."""
    return f"kitscenes_mmdet3d {ksm.__version__} from {osp.dirname(osp.abspath(ksm.__file__))}"
