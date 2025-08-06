from scipy.spatial.transform import Rotation as R
import numpy as np

# 주어진 값: x, y, z, roll, pitch, yaw
x, y, z = -0.05602002, -0.12152772, -0.08732802
roll, pitch, yaw = 1.5879010610657749, -1.492164552026637, 0.021278341717370492

# Rotation matrix from roll, pitch, yaw (in radians)
r = R.from_euler('xyz', [roll, pitch, yaw])
R_mat = r.as_matrix()

# Create 4x4 extrinsic matrix
extrinsic = np.eye(4)
extrinsic[:3, :3] = R_mat
extrinsic[:3, 3] = [x, y, z]

# Flatten to list for JSON export
extrinsic_list = extrinsic.flatten().tolist()
print(extrinsic_list)