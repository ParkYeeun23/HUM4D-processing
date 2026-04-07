# -*- coding: utf-8 -*-
"""
Batch render ALL PKL motions to MP4 using REAL SMPL mesh (smplx)
Visual style:
- Light blue mesh
- Gray checkerboard ground
- White background

No interactive window (stable + fast). Optionally enable preview.

Requires:
  pip install numpy torch smplx trimesh pyrender opencv-python tqdm PyOpenGL PyOpenGL_accelerate
"""

import os
import pickle
import numpy as np
import torch
import smplx
import trimesh
import pyrender
import cv2
from tqdm import tqdm

# PATHS
SMPL_DIR = r"..\SMPL_python_v.1.1.0\SMPL_python_v.1.1.0"
PKL_FOLDER = r"mocap"
OUT_FOLDER = os.path.join(PKL_FOLDER, "mp4")


# SETTINGS
GENDER = "neutral"
FPS = 15.0
SCALE = 0.01         # Maya cm -> meters. If your trans already meters, set 1.0
WIDTH = 1920
HEIGHT = 1080
SHOW_PREVIEW = False  # True to see a live window; ESC stops early

# Ground
CHECKER_SIZE = 1.0     # tile size in meters
NUM_TILES = 12         # ground spans [-NUM_TILES, NUM_TILES) tiles

# Camera 
CAM_POS = np.array([0.0, 1.2, 3.0], dtype=np.float32)

# OUTPUT FOLDER
os.makedirs(OUT_FOLDER, exist_ok=True)

# INIT SMPLX 
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

smpl = smplx.create(
    model_path=SMPL_DIR,   # NOTE: parent folder that contains "smpl/SMPL_NEUTRAL.pkl"
    model_type="smpl",
    gender=GENDER,
    ext="pkl",
    num_betas=10,
).to(device)

faces = smpl.faces

renderer = pyrender.OffscreenRenderer(WIDTH, HEIGHT)

# White background + mild ambient
scene = pyrender.Scene(
    bg_color=[1.0, 1.0, 1.0, 1.0],
    ambient_light=[0.6, 0.6, 0.6]
)

# Camera
camera = pyrender.PerspectiveCamera(yfov=np.pi / 3.0)
cam_pose = np.eye(4, dtype=np.float32)
cam_pose[:3, 3] = CAM_POS
scene.add(camera, pose=cam_pose)

# Lighting 
key_light = pyrender.DirectionalLight(color=np.ones(3), intensity=1.2)
fill_light = pyrender.DirectionalLight(color=np.ones(3), intensity=1.0)
scene.add(key_light, pose=cam_pose)
scene.add(fill_light, pose=cam_pose)

# Checkerboard ground 
for x in range(-NUM_TILES, NUM_TILES):
    for z in range(-NUM_TILES, NUM_TILES):
        if (x + z) % 2 == 0:
            color = [0.75, 0.75, 0.75, 1.0]  # light gray
        else:
            color = [0.55, 0.55, 0.55, 1.0]  # dark gray

        tile = trimesh.creation.box(extents=(CHECKER_SIZE, 0.01, CHECKER_SIZE))
        tile.apply_translation((x * CHECKER_SIZE, -1.0, z * CHECKER_SIZE))

        material = pyrender.MetallicRoughnessMaterial(
            baseColorFactor=color,
            metallicFactor=0.0,
            roughnessFactor=1.0
        )
        scene.add(pyrender.Mesh.from_trimesh(tile, material=material, smooth=False))

mesh_material = pyrender.MetallicRoughnessMaterial(
    baseColorFactor=[0.55, 0.75, 0.95, 1.0],  # light blue
    metallicFactor=0.1,
    roughnessFactor=0.95
)

mesh_node = None

# BATCH PROCESS
pkls = [f for f in os.listdir(PKL_FOLDER) if f.lower().endswith(".pkl")]
pkls.sort()

print("PKL folder:", PKL_FOLDER)
print("Output mp4 folder:", OUT_FOLDER)
print("Total PKLs:", len(pkls))

dt_ms = int(1000 / FPS)

for fn in pkls:
    pkl_path = os.path.join(PKL_FOLDER, fn)
    out_mp4 = os.path.join(OUT_FOLDER, fn[:-4] + ".mp4")

    print("\nRendering:", fn)

    with open(pkl_path, "rb") as f:
        motion = pickle.load(f)

    pose = np.asarray(motion["pose"], dtype=np.float32)    # (F,24,3) axis-angle rad
    trans = np.asarray(motion["trans"], dtype=np.float32)  # (F,3)
    F = pose.shape[0]

    betas = np.zeros((10,), dtype=np.float32)
    if "betas" in motion:
        b = np.asarray(motion["betas"], dtype=np.float32).reshape(-1)
        betas[:min(10, len(b))] = b[:min(10, len(b))]

    trans = trans * SCALE
    betas_t = torch.tensor(betas, device=device).unsqueeze(0)

    # MP4 writer
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(out_mp4, fourcc, FPS, (WIDTH, HEIGHT))

    for fidx in tqdm(range(F), leave=False):
        if SHOW_PREVIEW and (cv2.waitKey(1) & 0xFF) == 27:
            break

        global_orient = torch.tensor(pose[fidx, 0], device=device).unsqueeze(0)              # (1,3)
        body_pose = torch.tensor(pose[fidx, 1:].reshape(-1), device=device).unsqueeze(0)     # (1,69)
        transl = torch.tensor(trans[fidx], device=device).unsqueeze(0)                        # (1,3)

        out = smpl(
            betas=betas_t,
            global_orient=global_orient,
            body_pose=body_pose,
            transl=transl,
        )

        verts = out.vertices[0].detach().cpu().numpy().astype(np.float32)

        tri = trimesh.Trimesh(vertices=verts, faces=faces, process=False)
        pr_mesh = pyrender.Mesh.from_trimesh(tri, material=mesh_material, smooth=True)

        if mesh_node is not None:
            scene.remove_node(mesh_node)
        mesh_node = scene.add(pr_mesh)

        color, _ = renderer.render(scene)
        frame = cv2.cvtColor(color, cv2.COLOR_RGB2BGR)

        writer.write(frame)

        if SHOW_PREVIEW:
            cv2.imshow("SMPL Batch Preview", frame)
            cv2.waitKey(dt_ms)

    writer.release()
    print("Saved:", out_mp4)

renderer.delete()
cv2.destroyAllWindows()

print("\nALL DONE.")
