import os.path as osp

import mmcv
import numpy as np
from mmdet.datasets import DATASETS
from mmdet.datasets.builder import PIPELINES

from . import kitscenes_map_eval_gt as ks_eval
from ..kitscenes_loading import FRAMEWORK, check_dataset, register_loaders, sample_image_refs
from .av2_offlinemap_dataset import CustomAV2OfflineLocalMapDataset, output_to_vecs

register_loaders(PIPELINES, framework=FRAMEWORK)


@DATASETS.register_module()
class CustomKITScenesOfflineLocalMapDataset(CustomAV2OfflineLocalMapDataset):
    """KITScenes from kitscenes-map-converter's MapTRv2 infos (``kitscenes_map_infos_<split>.pkl``).

    The infos have the fields of MapTRv2's AV2 converter, with the images named by reference instead of
    ``img_fpath``: they are read through the kitscenes API under ``data_root`` (the KITScenes release root, extracted
    or zips) by ``LoadMultiViewImagesFromKITScenes``. Everything else is the AV2 dataset, except the evaluation:

    - ``label_recipe`` (the config's): infos converted with another recipe are refused.
    - Evaluation and submissions use the infos' ``metadata.eval_tokens`` (the scored frames), not ``load_interval``.
    - The evaluation GT is written once per process to ``kitscenes_gt_map_anns_<split>_<key>.json`` in
      ``eval_gt_dir`` (the training sets it to the work dir; ``tools/test.py``: next to the results), or to
      ``map_ann_file`` if given. The key covers the infos' ``metadata.labels_id``, the evaluated
      tokens and the GT settings; a GT with another key is refused, and predictions are
      paired with it by token (a missing / extra / duplicate token is an error).
    - Label-free infos (``metadata.has_labels=False``, test splits) can only be formatted (``tools/test.py
      --format-only``); every ``format_results`` writes a kitscenes-map-eval submission ``kitscenes_map_submission.json``
      next to the MapTR results.

    At start-up kitscenes-mmdet3d's ``check_dataset`` refuses a pipeline that decodes on the GPU
    (``img_decoder='dali'``) with a transform that cannot be replayed there, a ``data_root`` without the images,
    images of other sizes than the infos', uncorrected cameras, a deferred decoder that is not installed, and an
    info file that does not fit the config (format and version, ``map_classes`` in the file's order, roi vs
    ``pc_range``, the ring cameras in the API's order, ``ego_frame``: the road frame the config's ``pc_range`` is
    for).
    """

    def __init__(self, *args, eval_gt_dir=None, ego_frame='road', label_recipe=None, **kwargs):
        # ego_frame: the frame the config's pc_range is for (the benchmark infos' road frame); other infos are refused
        # the config's label_recipe ("default" / "paper-v2.0.0"): infos of another recipe are refused (None: no check)
        self.label_recipe = label_recipe
        super().__init__(*args, **kwargs)
        self.eval_gt_dir = eval_gt_dir
        self.ego_frame = self.ann_metadata.get('ego_frame', ego_frame)  # benchmark infos: "road"
        self._eval_gt_key = None
        self._eval_gt_written = None
        self._eval_gt_file = None
        self._results_root = None
        if not self.has_labels and not self.test_mode:
            raise ValueError(f'{self.ann_file}: label-free infos (metadata.has_labels=False, a test split) cannot be '
                             'trained on; use them with tools/test.py --format-only (docs/kitscenes.md)')
        ks_eval.warn_empty_frames(self.ann_file, self.ann_metadata, self.data_infos, self.MAPCLASSES, self.test_mode)
        check_dataset(self.data_root, self.data_infos, self.pipeline, what=self.ann_file, metadata=self.ann_metadata,
                      classes=self.MAPCLASSES, roi=self.pc_range, ego_frame=ego_frame)

    def load_annotations(self, ann_file):
        data = mmcv.load(ann_file, file_format='pkl')
        self.ann_metadata = ks_eval.check_infos(ann_file, data)
        self.has_labels = ks_eval.has_labels(self.ann_metadata)
        self.labels_id = ks_eval.labels_id(ann_file, self.ann_metadata)
        ks_eval.check_label_recipe(ann_file, self.ann_metadata, self.label_recipe)
        if self.test_mode:
            # evaluation and submissions: the scored frames the infos state (metadata.eval_tokens), not load_interval
            if self.load_interval != 1:
                print(f"KITScenes: load_interval={self.load_interval} ignored in test mode; the infos' "
                      'metadata.eval_tokens select the scored frames')
            data_infos = ks_eval.eval_samples(ann_file, self.ann_metadata, data['samples'])
        else:
            data_infos = list(sorted(data['samples'], key=lambda e: e['timestamp']))[::self.load_interval]
        for info in data_infos:
            info.setdefault('annotation', {})  # label-free (test) infos
            for cam in info['cams'].values():
                cam.setdefault('img_fpath', None)  # no path: the loader reads img_refs
        self.metadata = None
        self.version = None
        return data_infos

    def get_data_info(self, index):
        input_dict = super().get_data_info(index)
        input_dict.update(img_refs=sample_image_refs(self.data_infos[index]), img_root=self.data_root)
        return input_dict

    # ---- evaluation GT ----

    def eval_gt_key(self):
        """Key of the evaluation GT: the infos' labels_id, the evaluated tokens and the GT settings."""
        if self._eval_gt_key is None:
            self._eval_gt_key = ks_eval.gt_key(
                self.labels_id, [info['token'] for info in self.data_infos], classes=list(self.MAPCLASSES),
                pc_range=list(self.pc_range), fixed_num=self.fixed_num, code_size=self.code_size,
                padding_value=self.padding_value, z_cfg=self.z_cfg, frames_id=self.ann_metadata.get('frames_id'))
        return self._eval_gt_key

    def eval_gt_path(self, gt_dir=None):
        if self.map_ann_file is not None:
            return self.map_ann_file
        gt_dir = self.eval_gt_dir or gt_dir
        assert gt_dir is not None, 'no directory for the evaluation GT (eval_gt_dir)'
        split = self.ann_metadata.get('split') or osp.splitext(osp.basename(self.ann_file))[0]
        return osp.join(gt_dir, f'kitscenes_gt_map_anns_{split}_{self.eval_gt_key()}.json')

    def ensure_eval_gt(self, gt_dir=None):
        """Write the evaluation GT once per process (and again when the key or the path changes)."""
        path = self.eval_gt_path(gt_dir)
        if self._eval_gt_written != (self.eval_gt_key(), path):
            self._format_gt(path)
            self._eval_gt_written = (self.eval_gt_key(), path)
        self._eval_gt_file = path
        return path

    def _format_gt(self, path=None):
        """Write the GT of the evaluated frames to ``path`` (default ``eval_gt_path()``), stamped with the key."""
        if not self.has_labels:
            raise ValueError(f'{self.ann_file}: label-free infos (metadata.has_labels=False) have no GT')
        path = path or self.eval_gt_path()
        print('Start to convert gt map format...')
        gt_annos = []
        prog_bar = mmcv.ProgressBar(len(self))
        for sample_id in range(len(self)):
            gt_sample_dict = self.vectormap_pipeline({}, self.data_infos[sample_id])
            gt_labels = gt_sample_dict['gt_labels_3d'].data.numpy()
            gt_vecs = gt_sample_dict['gt_bboxes_3d'].data.instance_list
            vectors = []
            for gt_label, gt_vec in zip(gt_labels, gt_vecs):
                coords = np.array(list(gt_vec.coords))
                vectors.append(dict(pts=coords[:, :self.code_size], pts_num=len(coords),
                                    cls_name=self.MAPCLASSES[gt_label], type=gt_label))
            gt_annos.append(dict(sample_token=self.data_infos[sample_id]['token'], vectors=vectors))
            prog_bar.update()
        meta = dict(gt_key=self.eval_gt_key(), labels_id=self.labels_id,
                    label_recipe=self.ann_metadata.get('label_recipe'), ann_file=osp.abspath(self.ann_file),
                    frames_id=self.ann_metadata.get('frames_id'), classes=list(self.MAPCLASSES), ego_frame=self.ego_frame)
        print('\n GT anns writes to', path)
        ks_eval.write_json(dict(meta=meta, GTs=gt_annos), path)
        return path

    # ---- predictions, submission, evaluation ----

    def format_results(self, results, jsonfile_prefix=None):
        self._results_root = jsonfile_prefix
        return super().format_results(results, jsonfile_prefix)

    def _format_bbox(self, results, jsonfile_prefix=None):
        """MapTR's ``av2map_results.json`` and the kitscenes-map-eval submission; the GT once per process."""
        assert len(results) == len(self), f'{len(results)} results for {len(self)} samples'
        print('Start to convert map detection format...')
        pred_annos = []
        for sample_id, det in enumerate(mmcv.track_iter_progress(results)):
            vectors = [dict(pts=vec['pts'], pts_num=len(vec['pts']), cls_name=self.MAPCLASSES[vec['label']],
                            type=vec['label'], confidence_level=vec['score']) for vec in output_to_vecs(det)]
            pred_annos.append(dict(sample_token=self.data_infos[sample_id]['token'], vectors=vectors))
        mmcv.mkdir_or_exist(jsonfile_prefix)
        res_path = osp.join(jsonfile_prefix, 'av2map_results.json')
        print('Results writes to', res_path)
        mmcv.dump(dict(meta=self.modality, results=pred_annos), res_path)
        roi = [self.pc_range[0], self.pc_range[1], self.pc_range[3], self.pc_range[4]]
        submission = ks_eval.make_submission(pred_annos, self.MAPCLASSES, roi, self.ann_metadata,
                                             ego_frame=self.ego_frame, extra_meta=dict(converted_from='maptr'))
        sub_path = osp.join(jsonfile_prefix, ks_eval.SUBMISSION_NAME)
        ks_eval.write_json(submission, sub_path)
        print('kitscenes-map-eval submission writes to', sub_path)
        if self.has_labels:
            root = self._results_root if self._results_root is not None else jsonfile_prefix
            self.ensure_eval_gt(osp.dirname(osp.abspath(root)))
        return res_path

    def _evaluate_single(self, result_path, logger=None, metric='chamfer', result_name='pts_bbox'):
        """The AV2 evaluation on the key-checked GT, with the predictions paired by token."""
        if not self.has_labels:
            raise ValueError(f'{self.ann_file}: label-free infos (metadata.has_labels=False) cannot be evaluated')
        result_path = osp.abspath(result_path)
        gt_path = self._eval_gt_file or self.ensure_eval_gt(osp.dirname(osp.dirname(result_path)))
        gt = ks_eval.check_gt(gt_path, self.eval_gt_key())
        preds = mmcv.load(result_path)
        aligned = ks_eval.align_by_token(preds['results'], gt['GTs'])
        if [r['sample_token'] for r in preds['results']] != [r['sample_token'] for r in aligned]:
            result_path = osp.splitext(result_path)[0] + '_by_gt_token.json'
            mmcv.dump(dict(preds, results=aligned), result_path)
        self.map_ann_file, configured = gt_path, self.map_ann_file  # the AV2 code reads the GT from map_ann_file
        try:
            return super()._evaluate_single(result_path, logger=logger, metric=metric, result_name=result_name)
        finally:
            self.map_ann_file = configured

    def evaluate(self, results, *args, **kwargs):
        if not self.has_labels:
            raise ValueError(f'{self.ann_file}: label-free infos (metadata.has_labels=False, a test split) cannot be '
                             'evaluated; tools/test.py --format-only writes the kitscenes-map-eval submission')
        return super().evaluate(results, *args, **kwargs)
