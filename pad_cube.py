"""Zero-pad a map to a cube, keeping every voxel at the same physical position (dock.py assumes a cubic box).
Usage: python pad_cube.py in.map out.map"""
import sys
import mrcfile, numpy as np

src, dst = sys.argv[1], sys.argv[2]
with mrcfile.open(src, permissive=True) as m:
    v = np.asarray(m.data, np.float32)
    p = np.array([m.voxel_size.x, m.voxel_size.y, m.voxel_size.z], float)
    o = np.array([m.header.origin.x, m.header.origin.y, m.header.origin.z], float)
    if not o.any():
        o = np.array([m.header.nxstart, m.header.nystart, m.header.nzstart], float) * p[::-1]
n = max(v.shape)
lo = [(n - s) // 2 for s in v.shape]                      # data is (z, y, x)
out = np.zeros((n, n, n), np.float32)
out[lo[0]:lo[0] + v.shape[0], lo[1]:lo[1] + v.shape[1], lo[2]:lo[2] + v.shape[2]] = v
o = o - np.array(lo[::-1]) * p                            # origin moves by the padding, in x, y, z
with mrcfile.new(dst, overwrite=True) as m:
    m.set_data(out)
    m.voxel_size = tuple(p)
    m.header.origin.x, m.header.origin.y, m.header.origin.z = o
print(f"{src} {v.shape[::-1]} -> {dst} {n}^3, origin {np.round(o, 2).tolist()}")
