"""KITScenes evaluation helpers: info checks, GT keyed on the labels, predictions paired by token, submissions.

The evaluation GT of MapTR-style datasets is a json written from the infos (``_format_gt``). It is named and
stamped with a key over the infos' ``metadata.labels_id`` (kitscenes-map-converter: changes whenever the labels or
frames could change), the frame tokens and the dataset settings that shape the GT (classes, range, points, ``load_interval``). A GT file whose key differs
from the current infos is refused, and predictions are paired with the GT by token, so a re-conversion can never be
evaluated against an old GT unnoticed.

Tokens (``<scene>_<frame index:04d>``) are opaque here.

The submission is a kitscenes-map-eval prediction document (``kitscenes_map_eval.formats``), the same as
``kitscenes_map_eval.from_maptr`` makes of MapTR's ``*map_results.json`` plus the provenance in ``meta``.
"""
import hashlib
import json
import os
import os.path as osp
import warnings

import numpy as np

SUBMISSION_FORMAT = 'kitscenes-map-eval/map-pred'
SUBMISSION_VERSION = 1
SUBMISSION_NAME = 'kitscenes_map_submission.json'


def _path(ann_file):
    """The path of an info file given as a path or an open file (mmdet3d passes ``open(local_path, 'rb')``)."""
    return getattr(ann_file, 'name', ann_file)


def check_infos(ann_file, data):
    """Check an info file's structure; returns its metadata (``{}`` for infos without it).

    Raises ``ValueError`` if ``metadata.num_samples`` disagrees with the samples or tokens repeat.
    """
    ann_file = _path(ann_file)
    metadata = dict(data.get('metadata') or {})
    samples = data['samples']
    n = metadata.get('num_samples')
    if n is not None and int(n) != len(samples):
        raise ValueError(f'{ann_file}: metadata.num_samples is {n} but the file has {len(samples)} samples '
                         '(truncated or mixed info file; convert again)')
    tokens = [s['token'] for s in samples]
    if len(set(tokens)) != len(tokens):
        dup = next(t for t in tokens if tokens.count(t) > 1)
        raise ValueError(f'{ann_file}: sample tokens are not unique (e.g. {dup!r}); convert again')
    return metadata


def has_labels(metadata):
    """False for label-free (test) infos (``metadata.has_labels``; infos without the key have labels)."""
    return bool(metadata.get('has_labels', True))


LABEL_RECIPES = ('default', 'paper-v2.0.0')


def check_label_recipe(ann_file, metadata, label_recipe):
    """Refuse infos converted with another label recipe than the config's ``label_recipe`` (None: no check)."""
    if label_recipe is None:
        return
    if label_recipe not in LABEL_RECIPES:
        raise ValueError(f'label_recipe {label_recipe!r}: expected one of {LABEL_RECIPES}')
    got = metadata.get('label_recipe')
    if got == label_recipe:
        return
    hint = (f'the config\'s label_recipe selects the converter output (OUT for "default", OUT_paper-v2.0.0 for '
            f'"paper-v2.0.0", or an explicit ann_root); convert with kitscenes-map-converter ROOT OUT_paper-v2.0.0 '
            f'--labels paper-v2.0.0 for the paper recipe (docs/kitscenes.md)')
    if got is None:
        raise ValueError(f'{_path(ann_file)}: no metadata.label_recipe, the config asks for {label_recipe!r}: {hint}')
    raise ValueError(f'{_path(ann_file)} was converted with label recipe {got!r}, the config asks for '
                     f'{label_recipe!r}: {hint}')


def eval_samples(ann_file, metadata, samples):
    """The scored samples of an info file, in the order of ``metadata.eval_tokens`` (evaluation and submissions).

    The converter states them in every info file (test infos too); the eval GT holds exactly these tokens.
    """
    tokens = metadata.get('eval_tokens')
    if tokens is None:
        raise ValueError(f'{_path(ann_file)}: no metadata.eval_tokens (the scored frames of the split); evaluation '
                         'and test submissions use them instead of load_interval. Convert again with the current '
                         'kitscenes-map-converter')
    by_token = {s['token']: s for s in samples}
    missing = [t for t in tokens if t not in by_token]
    if missing:
        raise ValueError(f'{_path(ann_file)}: {len(missing)} of metadata.eval_tokens are not samples of the file '
                         f'(e.g. {missing[0]!r}); convert again')
    if len(set(tokens)) != len(tokens):
        raise ValueError(f'{_path(ann_file)}: metadata.eval_tokens repeat tokens; convert again')
    return [by_token[t] for t in tokens]


def labels_id(ann_file, metadata):
    """``metadata.labels_id`` of the infos (kitscenes-map-converter writes it into every info file)."""
    lid = metadata.get('labels_id')
    if not lid:
        raise ValueError(f'{_path(ann_file)}: no metadata.labels_id; convert with kitscenes-map-converter')
    return str(lid)


def gt_key(labels_id_, tokens, **settings):
    """Key of an evaluation GT: the labels, the evaluated tokens (in order) and the settings that shape the GT."""
    payload = json.dumps(dict(labels_id=labels_id_, tokens=list(tokens), settings=settings), sort_keys=True,
                         default=lambda x: np.asarray(x).tolist())
    return hashlib.sha256(payload.encode()).hexdigest()[:16]


def warn_empty_frames(ann_file, metadata, data_infos, classes, test_mode):
    """Warn when labelled infos keep frames without any GT element (the KITScenes recipe drops them)."""
    if not has_labels(metadata):
        return
    if metadata.get('drop_empty') is True:
        return
    empty = sum(1 for info in data_infos
                if not any(len(info.get('annotation', {}).get(c, ())) for c in classes))
    if empty:
        warnings.warn(f'{ann_file}: {empty} of {len(data_infos)} frames have no GT element of the configured '
                      f'classes ({"evaluated" if test_mode else "trained"} as empty frames). The KITScenes '
                      'recipe converts train and val with drop-empty (the converter default; --keep-empty '
                      'turns it off).')


def check_gt(path, key):
    """Load a GT json written by ``_format_gt`` and refuse it unless it carries ``key``."""
    with open(path) as f:
        doc = json.load(f)
    got = (doc.get('meta') or {}).get('gt_key')
    if got != key:
        raise ValueError(f'evaluation GT {path} was made from other infos or settings (key {got!r}, the current '
                         f'infos give {key!r}); it is written again by the evaluation, do not pass an old one')
    return doc


def align_by_token(gen_results, annotations, what='predictions'):
    """Predictions reordered to the GT's order, paired by ``sample_token``.

    Raises ``ValueError`` on a duplicate, missing or extra token.
    """
    gt_tokens = [a['sample_token'] for a in annotations]
    by_token = {}
    dups = []
    for r in gen_results:
        t = r['sample_token']
        if t in by_token:
            dups.append(t)
        by_token[t] = r
    gt_set = set(gt_tokens)
    missing = [t for t in gt_tokens if t not in by_token]
    extra = [t for t in by_token if t not in gt_set]
    if dups or missing or extra:
        parts = []
        for name, lst in (('duplicate', dups), ('missing', missing), ('extra (not in the GT)', extra)):
            if lst:
                parts.append(f'{len(lst)} {name} tokens, e.g. {lst[0]!r}')
        raise ValueError(f'{what} do not match the evaluation GT by token: ' + '; '.join(parts))
    return [by_token[t] for t in gt_tokens]


def make_submission(pred_annos, classes, roi, metadata, ego_frame=None, extra_meta=None):
    """A kitscenes-map-eval prediction document of MapTR-style prediction entries.

    ``pred_annos``: ``[{"sample_token", "vectors": [{"pts", "cls_name", "confidence_level"}]}]`` (every
    evaluated sample, also those without predictions). Like kitscenes-map-eval's ``from_maptr``, polylines with fewer
    than 2 points are dropped; so are polylines with non-finite points (counted in ``meta.dropped_nonfinite``).
    """
    samples = {}
    nonfinite = 0
    for entry in pred_annos:
        per_class = {}
        for vec in entry['vectors']:
            pts = np.asarray(vec['pts'], dtype=np.float64)
            if pts.ndim != 2 or len(pts) < 2:
                continue
            score = float(vec['confidence_level'])
            if not (np.isfinite(pts).all() and np.isfinite(score)):
                nonfinite += 1
                continue
            per_class.setdefault(vec['cls_name'], []).append(dict(points=pts.tolist(), score=score))
        samples[entry['sample_token']] = per_class
    frame = metadata.get('ego_frame', ego_frame)
    meta = dict(classes=list(classes), roi=[float(v) for v in roi], ego_frame=frame,
                labels_id=metadata.get('labels_id'), label_recipe=metadata.get('label_recipe'),
                frames_id=metadata.get('frames_id'), eval_frames=metadata.get('eval_frames'),
                split=metadata.get('split'), has_labels=has_labels(metadata), num_samples=len(samples))
    meta.update(extra_meta or {})
    if nonfinite:
        meta['dropped_nonfinite'] = nonfinite
    meta = {k: v for k, v in meta.items() if v is not None}
    return dict(format=SUBMISSION_FORMAT, version=SUBMISSION_VERSION, meta=meta, samples=samples)


def write_json(doc, path):
    os.makedirs(osp.dirname(osp.abspath(path)), exist_ok=True)
    tmp = f'{path}.tmp{os.getpid()}'
    with open(tmp, 'w') as f:
        json.dump(doc, f, default=_jsonable)
    os.replace(tmp, path)


def _jsonable(x):
    if isinstance(x, (np.ndarray, np.generic)):
        return x.tolist()
    raise TypeError(f'not JSON serializable: {type(x).__name__}')
