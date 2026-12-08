# MapTRv2 on KITScenes: training environment (build context: the repository root). See docs/kitscenes.md.
#
#   docker build -f docker/kitscenes/Dockerfile -t kitscenes-port/maptrv2:$(git rev-parse --short HEAD) .
#
# The KITScenes packages are pinned by git tag below (the kitscenes API with its map extra, kitscenes-mmdet3d, the
# image loading): the API from KITSCENES_API_GIT (github.com/KIT-MRT/kitscenes), kitscenes-mmdet3d from KITSCENES_GIT
# (github.com/KITScenes). Another source (a wheel or source tree copied into
# the build context): --build-arg KITSCENES_API="kitscenes[map] @ file:///workspace/MapTR/<wheel>" (and
# KITSCENES_MMDET3D likewise).
#
# Stack: MapTRv2's (Python 3.8, torch 1.9, mmcv-full 1.4.0, mmdet 2.14, mmseg 0.14.1, its own mmdet3d 0.17.2) as close
# as the kitscenes API allows (Python >= 3.9, numpy >= 1.22):
#   Python 3.9, torch 1.10.2+cu113, mmcv-full 1.4.0 (prebuilt for cu113/torch1.10), mmdet 2.14.0, mmsegmentation
#   0.14.1, MapTR's mmdetection3d 0.17.2 (accepts mmcv-full <= 1.4.0, hence torch 1.10: the first mmcv-full built for
#   torch 1.11 is 1.4.7), numpy 1.23.5 (still has the np.int / np.float aliases the code uses), numba 0.56.4 (0.48
#   has no Python 3.9 build), shapely 1.8.5, av2 0.2.1, NVIDIA DALI 1.50 (img_decoder="dali").
FROM nvidia/cuda:11.3.1-cudnn8-devel-ubuntu20.04

# GPU architectures the CUDA ops are compiled for (no GPU is visible during the build); Ada (8.9) runs the 8.6 code
ARG TORCH_CUDA_ARCH_LIST="6.1;7.0;7.5;8.0;8.6+PTX"
ARG MAX_JOBS=8

ENV DEBIAN_FRONTEND=noninteractive
RUN apt-get update && apt-get install -y --no-install-recommends \
        python3.9 python3.9-dev python3.9-venv python3.9-tk \
        git wget ca-certificates build-essential ninja-build \
        libglib2.0-0 libgl1 libsm6 libxext6 libxrender1 \
    && rm -rf /var/lib/apt/lists/*

# Python 3.9 virtual environment as the default python / pip
RUN python3.9 -m venv /opt/venv
ENV PATH=/opt/venv/bin:$PATH
ENV TORCH_CUDA_ARCH_LIST=${TORCH_CUDA_ARCH_LIST}
ENV FORCE_CUDA=1
ENV MAX_JOBS=${MAX_JOBS}
# pins every pip install below respects: without them mmcv-full pulls opencv-python 5 and with it numpy 2, and torch
# fails with "_ARRAY_API not found"
RUN printf 'numpy==1.23.5\nopencv-python==4.11.0.86\nshapely==1.8.5.post1\nsetuptools==59.5.0\n' > /opt/constraints.txt
ENV PIP_CONSTRAINT=/opt/constraints.txt
RUN pip install --no-cache-dir --upgrade "pip<24.1" setuptools==59.5.0 wheel

RUN pip install --no-cache-dir torch==1.10.2+cu113 torchvision==0.11.3+cu113 \
        --extra-index-url https://download.pytorch.org/whl/cu113
RUN pip install --no-cache-dir numpy==1.23.5
# old yapf: mmcv's config pretty-printer breaks with yapf >= 0.40.2
RUN pip install --no-cache-dir yapf==0.40.1
RUN pip install --no-cache-dir mmcv-full==1.4.0 -f https://download.openmmlab.com/mmcv/dist/cu113/torch1.10.0/index.html
RUN pip install --no-cache-dir mmdet==2.14.0 mmsegmentation==0.14.1

# mmdetection3d 0.17.2 (MapTR's copy) and the GKT op, compiled into site-packages (not editable), so a checkout can be
# mounted over /workspace/MapTR at run time. Their runtime pins (numba 0.48, numpy < 1.20, networkx < 2.3) do not
# exist for Python 3.9: the dependencies are installed explicitly below.
COPY mmdetection3d /workspace/MapTR/mmdetection3d
WORKDIR /workspace/MapTR/mmdetection3d
RUN pip install --no-cache-dir --no-build-isolation --no-deps -v .
COPY projects/mmdet3d_plugin/maptr/modules/ops/geometric_kernel_attn /tmp/geometric_kernel_attn
WORKDIR /tmp/geometric_kernel_attn
RUN pip install --no-cache-dir --no-build-isolation --no-deps -v .
RUN pip install --no-cache-dir numba==0.56.4 networkx==2.5.1 nuscenes-devkit==1.1.11 lyft_dataset_sdk plyfile \
        scikit-image==0.19.3 tensorboard "trimesh==2.35.39" shapely==1.8.5.post1 av2==0.2.1 "ipython<8.13"

# NVIDIA DALI for img_decoder="dali" (camera JPEGs decoded on the GPU; the CUDA 11 build brings its own nvJPEG,
# independent of the CUDA 11.3 torch build)
RUN pip install --no-cache-dir --extra-index-url https://pypi.nvidia.com nvidia-dali-cuda110==1.50.0

WORKDIR /workspace/MapTR/ckpts
RUN wget -q https://download.pytorch.org/models/resnet50-19c8e357.pth

COPY . /workspace/MapTR
WORKDIR /workspace/MapTR
# The KITScenes packages, pinned by tag (docs/kitscenes.md): the API (reads the images; the map extra brings lanelet2)
# and kitscenes-mmdet3d (the image loader, deferred decoding). Declared here, so other sources do not rebuild the
# layers above. This image trains and evaluates with MapTR's own code: no converter, no kitscenes-map-eval.
ARG KITSCENES_GIT=https://github.com/KITScenes
ARG KITSCENES_API_GIT=https://github.com/KIT-MRT/kitscenes.git
ARG KITSCENES_API="kitscenes[map] @ git+${KITSCENES_API_GIT}@v0.2.0"
ARG KITSCENES_MMDET3D="kitscenes-mmdet3d @ git+${KITSCENES_GIT}/kitscenes-mmdet3d.git@v0.2.0"
# a git URL or a source tree is built in an isolated environment that needs setuptools >= 61: there the constraints
# without the setuptools pin apply (numpy / opencv / shapely stay pinned)
RUN grep -v '^setuptools' /opt/constraints.txt > /opt/constraints-api.txt && \
    PIP_CONSTRAINT=/opt/constraints-api.txt pip install --no-cache-dir "${KITSCENES_API}" "${KITSCENES_MMDET3D}" && \
    python -c "import setuptools, numpy; assert setuptools.__version__ == '59.5.0' and numpy.__version__ == '1.23.5'"

# check the stack once at build time (the plugin imports mmdet3d, its CUDA ops, the GKT op and kitscenes-mmdet3d)
RUN python -c "import numpy, shapely, torch, mmcv, mmdet, mmseg, mmdet3d, kitscenes, nvidia.dali; \
import projects.mmdet3d_plugin; \
from projects.mmdet3d_plugin.kitscenes_loading import LoadMultiViewImagesFromKITScenes, decode_deferred_images, source; \
assert numpy.__version__ == '1.23.5' and shapely.__version__.startswith('1.8'); \
print('stack:', torch.__version__, mmcv.__version__, mmdet.__version__, mmseg.__version__, mmdet3d.__version__, \
numpy.__version__, 'kitscenes', kitscenes.__version__, 'dali', nvidia.dali.__version__, '|', source())"

CMD ["/bin/bash"]
