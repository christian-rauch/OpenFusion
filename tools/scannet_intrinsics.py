#!/usr/bin/env python3
"""Print the colour intrinsics of a ScanNet .sens file scaled to the depth resolution (as
published by scannet_publisher on /camera/color/camera_info). Reads the header only.

usage: python3 tools/scannet_intrinsics.py <scene>.sens > sample/scannetlive/intrinsics.txt"""
import struct, sys
import numpy as np
f = open(sys.argv[1], "rb")
version = struct.unpack("I", f.read(4))[0]
strlen = struct.unpack("Q", f.read(8))[0]
f.read(strlen)
Kc = np.frombuffer(f.read(64), np.float32).reshape(4, 4)
f.read(64 * 3)  # extrinsic_color, intrinsic_depth, extrinsic_depth
f.read(8)       # compression types
cw, ch, dw, dh = struct.unpack("IIII", f.read(16))
K = Kc[:3, :3].astype(np.float64).copy()
K[0] *= dw / cw; K[1] *= dh / ch; K[2] = [0, 0, 1]
np.savetxt(sys.stdout, K, fmt="%.6f")
