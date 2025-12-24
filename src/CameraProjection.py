import numpy as np
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d.art3d import Poly3DCollection

# Pyramid geometry (world space) 

base_size = 2.0
half = base_size / 2.0
apex_height = 2.0

V0 = np.array([-half, -half, 0.0])
V1 = np.array([ half, -half, 0.0])
V2 = np.array([ half,  half, 0.0])
V3 = np.array([-half,  half, 0.0])
V4 = np.array([ 0.0,   0.0,  apex_height])

vertices = np.stack([V0, V1, V2, V3, V4], axis=0)  # (5, 3)

faces = [
    [0, 1, 2, 3],  # base
    [0, 1, 4],     # side 1
    [1, 2, 4],     # side 2
    [2, 3, 4],     # side 3
    [3, 0, 4],     # side 4
]

face_colors = [
    "#aaaaaa",  # base
    "#ff5555",  # side 1
    "#55ff55",  # side 2
    "#5555ff",  # side 3
    "#ffaa00",  # side 4
]

pyr_world_h = np.hstack([vertices, np.ones((vertices.shape[0], 1))])

# Camera (view) and projection

T = np.array([
    [1, 0, 0,  0],
    [0, 1, 0, -5],
    [0, 0, 1, -8],
    [0, 0, 0,  1],
], dtype=float)

fov = np.deg2rad(60.0)
aspect = 1.0
near, far = 1.0, 50.0
f = 1.0 / np.tan(fov / 2.0)

P_persp = np.array([
    [f / aspect, 0,  0,                          0],
    [0,          f,  0,                          0],
    [0,          0, (far+near)/(near-far), (2*far*near)/(near-far)],
    [0,          0, -1,                          0],
], dtype=float)

def project_points_homogeneous(points_h, T_view, P):
    pts_cam = (T_view @ points_h.T).T
    pts_clip = (P @ pts_cam.T).T
    w = pts_clip[:, 3:4]
    pts_ndc = pts_clip[:, :3] / w
    x_img = pts_ndc[:, 0]
    y_img = pts_ndc[:, 1]
    return pts_cam[:, :3], np.stack([x_img, y_img], axis=1)

pts_cam3d, pts_img2d = project_points_homogeneous(pyr_world_h, T, P_persp)

# Visualization 

fig = plt.figure(figsize=(10, 5))

ax3d = fig.add_subplot(1, 2, 1, projection='3d')

poly3d = []
for face in faces:
    poly3d.append([vertices[i] for i in face])

mesh = Poly3DCollection(poly3d, facecolors=face_colors, edgecolors='k', alpha=0.9)
ax3d.add_collection3d(mesh)

# Camera position and viewing direction (toward origin)
cam_pos = np.array([0.0, 5.0, 8.0])
look_at = np.array([0.0, 0.0, 0.0])
cam_dir = look_at - cam_pos  # direction vector

ax3d.scatter(*cam_pos, color='black', s=40)
ax3d.text(*cam_pos, "Camera", color='black')

# Arrow showing where the camera is looking
ax3d.quiver(
    cam_pos[0], cam_pos[1], cam_pos[2],
    cam_dir[0], cam_dir[1], cam_dir[2],
    length=3.0, normalize=True, color='black'
)

ax3d.set_title("Colored pyramid in 3D (with camera direction)")
ax3d.set_xlabel("X")
ax3d.set_ylabel("Y")
ax3d.set_zlabel("Z")
ax3d.set_xlim(-3, 3)
ax3d.set_ylim(-1, 7)
ax3d.set_zlim(-1, 5)
ax3d.view_init(elev=20, azim=-60)
ax3d.set_box_aspect([1,1,1])

# 2D projection
ax2d = fig.add_subplot(1, 2, 2)
for face, color in zip(faces, face_colors):
    pts = pts_img2d[face]
    xs = pts[:, 0]
    ys = pts[:, 1]
    ax2d.fill(xs, ys, facecolor=color, edgecolor='k', alpha=0.9)

for i, (x, y) in enumerate(pts_img2d):
    ax2d.text(x, y, str(i), fontsize=8, ha='center', va='center')

ax2d.set_title("Perspective projection on image plane (colored faces)")
ax2d.set_xlabel("x")
ax2d.set_ylabel("y")
ax2d.axhline(0, color='black', linewidth=0.5)
ax2d.axvline(0, color='black', linewidth=0.5)
ax2d.set_aspect('equal', adjustable='box')
ax2d.grid(True)

plt.tight_layout()
plt.show()
