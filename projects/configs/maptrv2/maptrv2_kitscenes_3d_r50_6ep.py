# KITScenes, 60 x 30 m, 3D: the AV2 config with the KITScenes data (docs/kitscenes.md).
# Differences: 6 ring cameras (3504 x 2272, scaled by 0.3 as on AV2: 1051 x 681), images read through the kitscenes
# API and decoded on the GPU (img_decoder), the KITScenes infos and GT (road frame: z = 0 on the road, as AV2's ego
# frame).
_base_ = ['./maptrv2_av2_3d_r50_6ep.py']

custom_imports = dict(imports=['projects.mmdet3d_plugin.datasets.kitscenes_offlinemap_dataset'],
                      allow_failed_imports=False)

img_norm_cfg = dict(mean=[123.675, 116.28, 103.53], std=[58.395, 57.12, 57.375], to_rgb=True)
map_classes = ['divider', 'ped_crossing', 'boundary']

model = dict(pts_bbox_head=dict(transformer=dict(num_cams=6)))

dataset_type = 'CustomKITScenesOfflineLocalMapDataset'
data_root = '/data/kitscenes'  # KITScenes release root, extracted or zips
# Label recipe of the infos: 'default' or 'paper-v2.0.0' (docs/kitscenes.md, "Reproducing the paper"); the dataset
# refuses infos converted with another recipe. It selects the converter output: OUT for 'default', OUT_paper-v2.0.0
# for 'paper-v2.0.0' (kitscenes-map-converter ROOT OUT --labels paper-v2.0.0); or set ann_root.
label_recipe = 'default'
labels_out = './data/kitscenes'  # kitscenes-map-converter ROOT ./data/kitscenes
ann_root = labels_out + ('' if label_recipe == 'default' else '_' + label_recipe) + '/maptrv2/'
# Camera JPEGs: "dali" decodes them on the training GPU with NVIDIA DALI (the dataloader workers only read the bytes
# and draw the augmentation parameters; resize, photometric distortion, normalize and pad are replayed on the GPU in
# the detector's forward). "cpu" is the fallback (the default of the code): decode with OpenCV in the dataloader
# workers (~1 s of CPU per sample, budget 4-8 workers per GPU). Same images up to decoder rounding (docs/kitscenes.md).
img_decoder = 'dali'
# Seconds a failed image read is retried (network mounts: expired Kerberos ticket, stale handle) before the error ends
# the training; None: $KITSCENES_READ_RETRY_S, else 600; 0: no retries.
read_retry_s = None

train_pipeline = [
    dict(type='LoadMultiViewImagesFromKITScenes', to_float32=True, padding=True, img_decoder=img_decoder,
         read_retry_s=read_retry_s),
    dict(type='RandomScaleImageMultiViewImage', scales=[0.3]),
    dict(type='PhotoMetricDistortionMultiViewImage'),
    dict(type='NormalizeMultiviewImage', **img_norm_cfg),
    dict(type='PadMultiViewImage', size_divisor=32),
    dict(type='MultiViewFormatBundle3D', with_gt=False, with_label=False, class_names=map_classes),
    dict(type='CustomCollect3D', keys=['img'])
]

test_pipeline = [
    dict(type='LoadMultiViewImagesFromKITScenes', to_float32=True, padding=True, img_decoder=img_decoder,
         read_retry_s=read_retry_s),
    dict(type='RandomScaleImageMultiViewImage', scales=[0.3]),
    dict(type='NormalizeMultiviewImage', **img_norm_cfg),
    dict(
        type='MultiScaleFlipAug3D',
        img_scale=(2048, 2048),
        pts_scale_ratio=1,
        flip=False,
        transforms=[
            dict(type='PadMultiViewImage', size_divisor=32),
            dict(type='MultiViewFormatBundle3D', with_gt=False, with_label=False, class_names=map_classes),
            dict(type='CustomCollect3D', keys=['img'])
        ])
]

# Infos: kitscenes-map-converter (benchmark profile) with drop-empty, its default: train and val without frames
# that have no GT element. Schedule: 6 epochs (the base config, as MapTRv2 on AV2 and the paper): a short default,
# longer training usually scores higher; an epoch is len(train infos).
# Val/test score the infos' metadata.eval_tokens (the converter's scored frames), not load_interval.
# Evaluation GT: map_ann_file=None, written to the work dir, keyed on the infos' metadata.labels_id and paired with
# the predictions by token (never next to the infos). Test submission: docs/kitscenes.md.
data = dict(
    train=dict(type=dataset_type, data_root=data_root, ann_file=ann_root + 'kitscenes_map_infos_train.pkl',
               label_recipe=label_recipe, pipeline=train_pipeline),
    val=dict(type=dataset_type, data_root=data_root, ann_file=ann_root + 'kitscenes_map_infos_val.pkl',
             label_recipe=label_recipe, load_interval=1, map_ann_file=None, pipeline=test_pipeline),
    test=dict(type=dataset_type, data_root=data_root, ann_file=ann_root + 'kitscenes_map_infos_val.pkl',
              label_recipe=label_recipe, load_interval=1, map_ann_file=None, pipeline=test_pipeline),
)

evaluation = dict(pipeline=test_pipeline)
