# MapTRv2 on KITScenes

**KITScenes:** [kitscenes.com](https://kitscenes.com/) · [dataset on Hugging Face](https://huggingface.co/datasets/KIT-MRT/KITScenes-Multimodal) · [paper](https://arxiv.org/abs/2606.02956) · [kitscenes API](https://github.com/KIT-MRT/kitscenes) · [kitscenes-map-perception](https://github.com/KITScenes/kitscenes-map-perception) (every map-perception project, one setup) · [all KITScenes repositories](https://github.com/KITScenes)

## KITScenes at a glance

| | |
| --- | --- |
| Configs | `projects/configs/maptrv2/maptrv2_kitscenes_3d_r50_6ep.py` (the AV2 3D config with the KITScenes data) |
| Cameras | the 6 ring cameras (3504 × 2272, JPEG), read through the [kitscenes API](https://github.com/KIT-MRT/kitscenes) by [kitscenes-mmdet3d](https://github.com/KITScenes/kitscenes-mmdet3d), from any copy of the release (zipped, extracted, half-size images) |
| Input | scaled by 0.3 as on AV2: 1051 × 681, padded to 1056 × 704 |
| Decoding | on the GPU with NVIDIA DALI (`img_decoder = 'dali'` in the configs); `'cpu'` decodes in the dataloader workers |
| ROI | 60 × 30 m, `pc_range` [-30, -15, -5, 30, 15, 3] |
| Classes | 3: `divider`, `ped_crossing`, `boundary` |
| Labels | [kitscenes-map-converter](https://github.com/KITScenes/kitscenes-map-converter) `--profile benchmark`: MapTRv2 AV2-offline infos at 10 Hz, 3D, road frame (z = 0 on the road) |
| Label recipes | `default` (IMU-refined ego motion, exact cut at the ROI) or `paper-v2.0.0` (the paper's labels); `label_recipe` in the config, the converter's `--labels` |
| Splits | train / val of the default geo split `v2.0.0_default_geosplit`; test without labels (the test GT is not published: submissions go to the benchmark) |
| Schedule | 6 epochs |
| Evaluation | MapTR's Chamfer AP (3D) on the converter's scored frames (frame index % 4 == 0 per scene), and a [kitscenes-map-eval](https://github.com/KITScenes/kitscenes-map-eval) submission `kitscenes_map_submission.json` |

## Where the code is

The port: `projects/mmdet3d_plugin/datasets/kitscenes_offlinemap_dataset.py`
(`CustomKITScenesOfflineLocalMapDataset`, a subclass of the AV2 offline dataset that only adds the image
references), the config `projects/configs/maptrv2/maptrv2_kitscenes_3d_r50_6ep.py` (the AV2 3D config with the
KITScenes data) and this page. Info files and GT come from
[kitscenes-map-converter](https://github.com/KITScenes/kitscenes-map-converter) (its MapTRv2 AV2-offline infos), the
images are read through the kitscenes API by
[kitscenes-mmdet3d](https://github.com/KITScenes/kitscenes-mmdet3d) (installed, pinned by tag) and
decoded on the GPU with NVIDIA DALI (`img_decoder`, below).

| What | Where |
| --- | --- |
| Dataset class | `projects/mmdet3d_plugin/datasets/kitscenes_offlinemap_dataset.py` |
| Config | `projects/configs/maptrv2/maptrv2_kitscenes_3d_r50_6ep.py` |
| Image loader `LoadMultiViewImagesFromKITScenes`, deferred (GPU) decoding, start-up checks | the package kitscenes-mmdet3d 0.2.0 (`kitscenes_mmdet3d.mmcv1`), imported only in `projects/mmdet3d_plugin/kitscenes_loading.py` (`source()` names the package in use) |
| Deferred branches of the image transforms, `MultiViewFormatBundle3D`, decode at the start of `forward` | `datasets/pipelines/{transform_3d,formating}.py`, `datasets/av2_offlinemap_dataset.py` (`union2one`), `maptr/detectors/{maptrv2,maptr}.py` |
| Training environment | `docker/kitscenes/Dockerfile` |

## Environment

MapTRv2 wants Python 3.8, torch 1.9, mmcv-full 1.4.0, mmdet 2.14, mmseg 0.14.1 and its own mmdet3d 0.17.2
(`docs/install.md`); the kitscenes API needs Python >= 3.9 and numpy >= 1.22. The closest stack that runs both is
the image of `docker/kitscenes/Dockerfile`:

| Package | Version | Why |
| --- | --- | --- |
| Python | 3.9 | kitscenes API |
| torch / torchvision | 1.10.2+cu113 / 0.11.3+cu113 | mmcv-full 1.4.0 is prebuilt for cu113 / torch 1.10 (for torch 1.11 the first is 1.4.7) |
| mmcv-full | 1.4.0 | MapTR's mmdetection3d 0.17.2 refuses mmcv-full > 1.4.0 |
| mmdet / mmsegmentation | 2.14.0 / 0.14.1 | as upstream |
| mmdet3d | 0.17.2 (`mmdetection3d/` of this repo) | as upstream, installed with `--no-deps` |
| numpy, opencv-python | 1.23.5, 4.11.0.86 (pinned by a constraints file) | kitscenes API (>= 1.22); the code still uses `np.int` / `np.float` (gone in 1.24); without the pins mmcv-full pulls opencv 5 and numpy 2 and torch fails with `_ARRAY_API not found` |
| numba, networkx | 0.56.4, 2.5.1 | mmdet3d pins numba 0.48 and networkx < 2.3, which do not exist for / do not import on Python 3.9; with numba >= 0.49 `numba.errors` is `numba.core.errors` (patched in `mmdetection3d/.../data_augment_utils.py`) |
| shapely, av2, nuscenes-devkit | 1.8.5.post1, 0.2.1, 1.1.11 | |
| setuptools | 59.5.0 | torch 1.10's tensorboard writer needs `distutils.version` |
| nvidia-dali-cuda110 | 1.50.0 | `img_decoder='dali'` |
| kitscenes (API) `[map]` | 0.2.0 (git tag `v0.2.0`) | reading the images; the map extra brings lanelet2 |
| kitscenes-mmdet3d | 0.2.0 (git tag `v0.2.0`) | the image loader, deferred decoding and replay, start-up checks |

The GKT op (`projects/mmdet3d_plugin/maptr/modules/ops/geometric_kernel_attn`) builds its CUDA kernels without a
visible GPU when `FORCE_CUDA=1` (the image sets it; its `setup.py` needed that check).

Build (the KITScenes packages are pinned by git tag in the Dockerfile: the API from `KITSCENES_API_GIT`
(github.com/KIT-MRT/kitscenes), kitscenes-mmdet3d from `KITSCENES_GIT` (github.com/KITScenes); no credentials):

```bash
docker build -f docker/kitscenes/Dockerfile -t kitscenes-port/maptrv2:$(git rev-parse --short HEAD) .
# other sources, e.g. wheels copied into the build context (the repository root):
#   --build-arg KITSCENES_API="kitscenes[map] @ file:///workspace/MapTR/wheels/kitscenes-0.2.0-py3-none-any.whl"
#   --build-arg KITSCENES_MMDET3D="kitscenes-mmdet3d @ file:///workspace/MapTR/wheels/kitscenes_mmdet3d-0.2.0-py3-none-any.whl"
# --build-arg MAX_JOBS=8 bounds the parallel compiler jobs (mmdet3d and the GKT op are compiled in the build)
```

The build prints the stack and `source()` (`kitscenes_mmdet3d 0.2.0 from /opt/venv/lib/python3.9/site-packages/...`).

The image has the code in `/workspace/MapTR` and `ckpts/resnet50-19c8e357.pth`. mmdet3d and the GKT op are installed
into site-packages (not editable), so a checkout can be mounted over `/workspace/MapTR` (then mount `ckpts/` too) or
anywhere on `PYTHONPATH`. Another kitscenes API (e.g. a development checkout) can be put first on `PYTHONPATH`
(`-e PYTHONPATH=/api:/workspace/MapTR` with the API's `kitscenes/` folder in `/api`); it imports `osmium` only when
SD maps are used.

Check the GPU decoding of an environment on the data (< 1 GB of GPU memory, a minute):

```bash
docker run --rm --gpus device=0 -v /path/to/kitscenes:/data:ro kitscenes-port/maptrv2:<tag> \
    python -m kitscenes_mmdet3d.check --data-root /data --device cuda:0 --decoders dali   # or kitscenes-mmdet3d-check
```

## Convert

```bash
KITSCENES_GIT=https://github.com/KITScenes   # kitscenes-map-converter, kitscenes-map-eval
pip install "kitscenes[map] @ git+https://github.com/KIT-MRT/kitscenes.git@v0.2.0" \
    "kitscenes-map-converter @ git+$KITSCENES_GIT/kitscenes-map-converter.git@v0.2.0" \
    "kitscenes-map-eval @ git+$KITSCENES_GIT/kitscenes-map-eval.git@v0.2.0"   # a separate env (Python 3.9-3.13)
kitscenes-map-converter $KITSCENES_ROOT ./data/kitscenes --workers 16   # --centerline for the _w_centerline variant
# -> data/kitscenes/maptrv2/kitscenes_map_infos_{train,val}.pkl (10 Hz, road frame)
kitscenes-map-converter $KITSCENES_ROOT ./data/kitscenes --splits test  # label-free test infos (test mode, below)
```

Train and val are written without frames that have no GT element (drop-empty, the converter default; `--keep-empty`
keeps them and the dataset warns); the evaluation follows the val infos' frames. Test infos (`test`,
`map_change_test`) have every frame, empty GT and `metadata.has_labels = False`. Tokens are
`<scene>_<frame index:04d>`; the port treats them as opaque.

## Train and evaluate

Set `data_root` (the KITScenes release root, extracted or zips) and `ann_root` in the config, then as for AV2:

```bash
./tools/dist_train.sh projects/configs/maptrv2/maptrv2_kitscenes_3d_r50_6ep.py 8
./tools/dist_test_map.sh projects/configs/maptrv2/maptrv2_kitscenes_3d_r50_6ep.py work_dirs/maptrv2_kitscenes_3d_r50_6ep/latest.pth 8
```

In docker (`NCCL_P2P_DISABLE=1` for hosts where multi-GPU runs hang silently because NCCL's peer-to-peer transport
is broken):

```bash
docker run --rm --gpus all --shm-size 32g --ipc host -e NCCL_P2P_DISABLE=1 -e KITSCENES_READ_RETRY_S=600 \
    -v /path/to/kitscenes:/data/kitscenes:ro -v /path/to/converter_out:/workspace/MapTR/data/kitscenes \
    -v /path/to/work_dirs:/workspace/MapTR/work_dirs kitscenes-port/maptrv2:<tag> \
    bash tools/dist_train.sh projects/configs/maptrv2/maptrv2_kitscenes_3d_r50_6ep.py 8
```

CPU checks in docker: `-e NVIDIA_VISIBLE_DEVICES=void` (where docker's default runtime exposes all GPUs without
`--gpus`), and `--network none`. `--resume-from` with a path that does not exist is an error (upstream MapTR starts a
fresh training).

Schedule: 6 epochs (the base config, as MapTRv2 on AV2 and the paper): a short default, longer training usually
scores higher; epoch-based, an epoch is the train infos' samples (`metadata.num_samples`), no sample count in the
config. Labels: `label_recipe = 'default'` at the top of the config selects the converter output (`OUT` =
`./data/kitscenes`, `OUT_paper-v2.0.0` for `'paper-v2.0.0'`, below) or set `ann_root`; the dataset refuses infos
converted with another recipe.

The evaluation is MapTRv2's Chamfer AP (reported under the AV2 metric names) on the infos' `metadata.eval_tokens`,
the converter's scored frames (default: frame index % 4 == 0 per scene; paper recipe: every 4th val sample), not
`load_interval`; infos without them are refused for evaluation.
**Evaluation GT:** written once per process to `kitscenes_gt_map_anns_<split>_<key>.json` in the work dir
(`tools/test.py`: next to its results under `test/<config>/`), never next to the infos (`ann_root` may be
read-only). The key covers the infos' `metadata.labels_id`, the scored tokens, `frames_id` and the GT settings (classes, `pc_range`, points); a GT file with
another key is refused and the predictions are paired with the GT by token (a missing, extra or duplicate token is
an error), so nothing has to be deleted after a re-conversion. `tools/test.py` needs the distributed launcher
(`dist_test_map.sh`), also on one GPU; it writes the predictions under `test/` of the working directory.

**Test mode (submission).** On the label-free test infos, without evaluation:

```bash
python -m torch.distributed.launch --nproc_per_node=8 tools/test.py projects/configs/maptrv2/maptrv2_kitscenes_3d_r50_6ep.py \
    work_dirs/maptrv2_kitscenes_3d_r50_6ep/latest.pth --launcher pytorch --format-only \
    --cfg-options data.test.ann_file=data/kitscenes/maptrv2/kitscenes_map_infos_test.pkl
# -> test/maptrv2_kitscenes_3d_r50_6ep/<time>/pts_bbox/kitscenes_map_submission.json
```

Every `format_results` (also each validation) writes `kitscenes_map_submission.json` next to `av2map_results.json`:
a kitscenes-map-eval prediction document (the same samples as `kitscenes_map_eval.from_maptr` of the
results file) with the frame tokens, `meta.classes`, `meta.roi` (from `pc_range`), `meta.ego_frame` (`road`, the
benchmark infos' frame), `meta.labels_id`, `meta.label_recipe`, `meta.frames_id` and `meta.split`, for the infos' scored frames. Training on and evaluating
label-free infos are refused. Check it with kitscenes-map-eval: `kitscenes-map-eval --pred <file>` (format, without
GT) or, for val, `kitscenes-map-eval --gt data/kitscenes/eval/kitscenes_map_gt_val.json --pred <file>` (the eval
GT holds the same scored frames). `data_root` is copied into the dataset dicts when
the config is read: with `--cfg-options` override `data.{train,val,test}.data_root` too.

## Reproducing the paper

The paper's labels come from the label recipe `paper-v2.0.0` (ego motion from the poses only, lanelet2's own region
cut, lanelet2 `1.2.3+kitscenes3`); the default recipe is better (IMU-refined poses, exact cut). With the kitscenes3
build of lanelet2 in the converter env:

```bash
kitscenes-map-converter $KITSCENES_ROOT ./data/kitscenes_paper-v2.0.0 --labels paper-v2.0.0
# config: label_recipe = 'paper-v2.0.0'   (ann_root -> ./data/kitscenes_paper-v2.0.0/maptrv2/)
```

The infos then score the paper's frames (every 4th val sample in order) with the 6-epoch config.

## img_decoder: decoding on the GPU (DALI)

The code defaults to `img_decoder='cpu'` (the loader, the transforms, the dataset); the KITScenes config sets
`'dali'` in one top-level variable, `img_decoder = 'dali'`, which the train, val and test pipelines use.

| `img_decoder` | Dataloader workers | Detector (`decode_deferred_images` at the start of `forward`) |
| --- | --- | --- |
| `'dali'` (the config) | read the JPEG bytes, compute shapes and camera matrices, draw the random augmentation parameters | decode with NVIDIA DALI (nvJPEG) and replay resize, photometric distortion, normalize, pad |
| `'cpu'` (fallback, the code's default) | read and decode with OpenCV, then the transforms as upstream | - |
| `'gpu'` | as `'dali'` | decode with `kitscenes.decode` (nvJPEG through torchvision): **leaks GPU memory with CUDA < 11.6, i.e. on this cu113 stack; do not train with it** |

Decoding the 6 JPEGs of 3504 x 2272 of a sample costs the workers about 1-2 s of CPU (budget 4-8 workers per GPU with
`'cpu'`); on the GPU it is milliseconds. To switch, change the line `img_decoder = 'dali'` of the config to `'cpu'`
(a `--cfg-options img_decoder=cpu` does not reach the pipelines, which were built from the variable when the config
was read; override `data.train.pipeline.0.img_decoder=cpu data.val.pipeline.0.img_decoder=cpu
data.test.pipeline.0.img_decoder=cpu` instead).

- `'cpu'` gives the images of a file loader bit for bit. `'dali'` differs by the decoder (nvJPEG vs. libjpeg-turbo)
  and the replay (torch vs. OpenCV): see the tests below. The camera matrices (`lidar2img` scaled by
  `diag(s, s, 1, 1)`, as MapTR does) and all metas are computed in the workers and identical in all modes.
- Replayed are the image transforms of the config: `RandomScaleImageMultiViewImage` (MapTR's size rounding,
  `int(h * s)`: 2272 x 3504 -> 681 x 1051), `PhotoMetricDistortionMultiViewImage` (mmdet's draws in the same order
  from the same numpy random stream, including the final channel swap), `NormalizeMultiviewImage`,
  `PadMultiViewImage`. `MultiViewFormatBundle3D` (instead of `DefaultFormatBundle3D`) and `union2one` pass the
  deferred JPEGs on as `DataContainer(DeferredJpegs, cpu_only=True)`; the detector decodes them (train and test, the
  queue frames too) on its device before the backbone.
- At start-up the dataset refuses a deferred pipeline with any other image transform
  (`check_deferred_pipeline`: `UnsupportedTransformError`, use `'cpu'` for such a pipeline) and a `data_root`
  without the images.
- GPU memory: DALI needs a few hundred MB per GPU in addition (one pipeline per device).

## Read retries

A network mount can fail for minutes in a training (expired Kerberos ticket on an NFS `sec=krb5` mount, a stale
file handle, a short `PermissionError` of a GPFS mount). A failed image read is retried with growing pauses (1, 2, 4,
..., 180 s: 10 min in total, below the 30 min NCCL timeout) and the dataset opened again before each retry; each retry
and the recovery are logged as warnings in the worker. `read_retry_s` (top-level variable of the config, passed to
the loader) sets the budget in seconds, `0` raises at once; `None` (the default) takes the environment variable
`KITSCENES_READ_RETRY_S`, else 600. A missing image (not-found while the data root is listable) fails after ~7 s;
corrupt data (the API's `ChecksumError`, a corrupt JPEG) and a directory where a file is expected fail at once; a
`PermissionError` (an expired Kerberos ticket) waits.

## kitscenes-mmdet3d

The image loading is the package kitscenes-mmdet3d 0.2.0, installed (Dockerfile, pinned by tag) and imported in one
place, `projects/mmdet3d_plugin/kitscenes_loading.py` (`import kitscenes_mmdet3d as ksm`, the loader from
`ksm.mmcv1`, torch parts on first use, `source()`). The dataset registers the loader with `register_loaders` and runs
`check_dataset` at start-up: replayable pipeline, the images, their sizes and image corrections, the deferred
decoders installed, and the info file (format and version, `map_classes` in the file's order, roi vs `pc_range`, the
ring cameras in the API's order, `ego_frame` road). Without network, install a local clone or wheel with
`pip install --no-deps <path>`.

## Differences to the AV2 config

- 6 ring cameras of 3504 x 2272 (AV2: 7), scaled by 0.3 as on AV2 (1051 x 681, padded to 1056 x 704); that is about
  twice AV2's pixels per sample. The order of the cameras comes from the infos.
- `LoadMultiViewImagesFromKITScenes` instead of `CustomLoadMultiViewImageFromFiles`, `MultiViewFormatBundle3D`
  instead of `DefaultFormatBundle3D` (the same for decoded images); everything else (GT, camera matrices, `can_bus`,
  temporal order by `timestamp`) is the AV2 dataset's, as the infos have its fields.
- `pc_range` stays [-30, -15, -5, 30, 15, 3]: the GT is in the road frame (z = 0 on the road), like AV2's ego frame.

## Tested

On a small KITScenes test set (570 train / 320 val frames, extracted and zip copies), kitscenes-map-converter infos
(format 3, road frame, ring cameras in the order of `kitscenes.CAMERA_RING_NAMES`), a development version of the
kitscenes API, in the image of `docker/kitscenes/Dockerfile` (one RTX 6000 Ada):

| Check | Result |
| --- | --- |
| Train and val datasets of the config, 2 samples each (train through `union2one`, val through `MultiScaleFlipAug3D`): `img_decoder='cpu'` vs. deferred, replayed on the CPU (OpenCV decode) | shapes (1, 6, 3, 704, 1056) / (6, 3, 704, 1056); all metas (`lidar2img`, shapes, `img_aug_matrix`, ...) and the GT identical; images: max 0.02 grey levels, none above 1 (photometric distortion included) |
| Extracted vs. zip copy | identical JPEG bytes, identical CPU-pipeline tensors |
| Start-up check | a deferred pipeline with a transform without a deferred branch is refused (`UnsupportedTransformError`); with `'cpu'` it builds |
| Val GT vs. the kitscenes-map-eval JSON; GT as predictions | 80 samples, element counts equal in every sample; AP = 1 for every class |
| `python -m kitscenes_mmdet3d.check --decoders dali` (a development version of kitscenes-mmdet3d), extracted and zips | mean 0.15 / max 3.9 grey levels to OpenCV (limits 0.5 / 8); ~60 ms per batch of 12 images; no memory growth over 30 decodes; 644 MiB reserved |
| Training with `img_decoder='dali'`, batch 1, 6 iterations (`dist_train.sh ... 1`) | losses finite (total 766 -> 722), 0.4-1.0 s per iteration after the first, data time 0.01-0.08 s, 6.4 GB allocated (9.9 GB on the GPU during the evaluation) |
| Evaluation after the epoch (extracted) and `dist_test_map.sh` on the checkpoint (zips), 8 val samples, `'dali'` | runs through, Chamfer AP computed (0 after 6 iterations) |
| CPU, the image rebuilt with kitscenes API 0.2.0 and kitscenes-mmdet3d 0.2.0 installed, kitscenes-map-converter infos: the dataset checks above, val GT vs. the converter's eval GT (80 scored frames), GT as predictions, test-mode submission, paper-recipe infos | passed (images max 0.0205 grey levels; mAP 1.0); GPU decoding not re-run |

Not tested: a full training or a training long enough for a meaningful AP; several GPUs; `img_decoder='gpu'`;
throughput of `'cpu'` vs. `'dali'` with many workers; the `_w_centerline` variant (no KITScenes config for it yet).
Before these tests the data side was checked in the MapQR image (mmcv 1.7, mmdet3d 1.0.0rc6, CPU): the GT projected
with the pipeline's `lidar2img` lands on the markings in the front camera.

`tools/train.py` and `tools/test.py` set the multiprocessing start method to `fork`: mmcv's `init_dist` otherwise
sets `spawn`, and spawned dataloader workers cannot pickle the nuScenes base class's evaluation config (`cannot
pickle 'dict_keys' object`, also on AV2).
