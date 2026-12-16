import os.path as osp
from openfusion.datasets import ICL, Replica, ScanNet, Kobuki, Live

BASE_PATH = osp.dirname(osp.dirname(osp.abspath(__file__)))

PARAMS = {
    # ScanNet .sens streamed via ROS (e.g. scannet_publisher): colour resized to the depth
    # resolution 640x480. Write the scene's intrinsics to sample/scannetlive/intrinsics.txt first:
    #   python3 tools/scannet_intrinsics.py <scene>.sens > sample/scannetlive/intrinsics.txt
    "scannetlive": {
        "dataset": Live,
        "path": "{}/sample/scannetlive/{}",
        "depth_scale": 1000.0,
        "depth_max": 5.0,
        "voxel_size": 8.0 / 512,
        "block_resolution": 8,
        "block_count": 100000, # will be increased automatically if needed
        "img_size": (640,480),
        "input_size": (640,480),
    },
    "kobuki": {
        "dataset": Kobuki,
        "path": "{}/sample/kobuki/{}",
        "depth_scale": 1000.0,
        "depth_max": 5.0,
        "voxel_size": 8.0 / 512,
        "block_resolution": 8,
        "block_count": 100000, # will be increased automatically if needed
        "img_size": (1280,720),
        "input_size": (1280,720),
    },
    "icl": {
        "dataset": ICL,
        "path": "{}/sample/icl/living_room/{}",
        "depth_scale": 5000.0,
        "depth_max": 5.0,
        "voxel_size": 8.0 / 512,
        "block_resolution": 8,
        "block_count": 20000,
        "img_size": (640,480),
        "input_size": (640,480)
    },
    "replica": {
        "dataset": Replica,
        "path": "{}/sample/replica/{}",
        "depth_scale": 6553.5,
        "depth_max": 5.0,
        "voxel_size": 8.0 / 512,
        "block_resolution": 8,
        "block_count": 20000,
        "img_size": (1200,680),
        "input_size": (600,340)
    },
    "scannet": {
        "dataset": ScanNet,
        "path": "{}/sample/scannet/{}",
        "depth_scale": 1000.0,
        "depth_max": 5.0,
        "voxel_size": 10.0 / 512,
        "block_resolution": 8,
        "block_count": 20000,
        "img_size": (640,480), # Resize RGB to match depth
        "input_size": (320,240)
    },
    "live": {
        "dataset": Live,
        "path": "{}/sample/live/{}",
        "depth_scale": 1000.0,
        "depth_max": 5.0,
        "voxel_size": 5.0 / 512,
        "block_resolution": 8,
        "block_count": 100000, # will be increased automatically if needed
        "img_size": (1280, 720),
        "input_size": (1280, 720),
    },
}


def get_config(dataset, scene):
    params = PARAMS[dataset].copy()
    params["path"] = params["path"].format(BASE_PATH, scene)
    return params