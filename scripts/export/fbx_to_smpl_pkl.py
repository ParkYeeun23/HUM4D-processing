# -*- coding: utf-8 -*-
"""
ULTRA-ROBUST BATCH FBX → SMPL PKL exporter
Uses EXACT provided skeleton hierarchy
For Maya 2020–2026
"""

import os
import pickle
import csv
import maya.cmds as cmds
import maya.api.OpenMaya as om


# USER PATHS

FBX_FOLDER = r""
CSV_PATH   = r"mocap_data.csv"

FPS = 15  

# EXACT JOINT ORDER
JOINTS = [
"m_avg_Pelvis",
"m_avg_L_Hip","m_avg_R_Hip",
"m_avg_Spine1",
"m_avg_L_Knee","m_avg_R_Knee",
"m_avg_Spine2",
"m_avg_L_Ankle","m_avg_R_Ankle",
"m_avg_Spine3",
"m_avg_L_Foot","m_avg_R_Foot",
"m_avg_Neck",
"m_avg_L_Collar","m_avg_R_Collar",
"m_avg_Head",
"m_avg_L_Shoulder","m_avg_R_Shoulder",
"m_avg_L_Elbow","m_avg_R_Elbow",
"m_avg_L_Wrist","m_avg_R_Wrist",
"m_avg_L_Hand","m_avg_R_Hand"
]

# CSV LOAD
def load_csv():
    d = {}
    with open(CSV_PATH, newline='', encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for r in reader:
            name = os.path.splitext(os.path.basename(r["motion"]))[0]
            start = int(r["15fps_start"])
            end = int(r["15fps_end"])
            d[name] = (start, end)
    return d

# HELPERS
def mat(node):
    m = cmds.getAttr(node + ".worldMatrix[0]")
    if isinstance(m, (list, tuple)) and len(m) == 1:
        m = m[0]
    return om.MMatrix(m)

def local(node):
    w = mat(node)
    p = cmds.listRelatives(node, parent=True, fullPath=True)
    if p:
        pw = mat(p[0])
        return w * pw.inverse()
    return w

def axis_angle(m):
    tm = om.MTransformationMatrix(m)
    q = tm.rotation(asQuaternion=True)
    axis, ang = q.asAxisAngle()
    return [axis.x * ang, axis.y * ang, axis.z * ang]

# EXPORT FBX
def export_fbx(fbx_path, csv_data):

    name = os.path.splitext(os.path.basename(fbx_path))[0]
    print("\n=== Processing:", name)

    if name not in csv_data:
        print("Not in CSV → skip")
        return

    start, end = csv_data[name]

    # new scene
    cmds.file(new=True, force=True)

    # FORCE 15 FPS BEFORE IMPORT
    cmds.currentUnit(time="15fps")

    # import fbx
    cmds.file(fbx_path, i=True, ignoreVersion=True)

    # verify fps
    current_fps = cmds.currentUnit(q=True, time=True)
    if current_fps != "15fps":
        print("WARNING: scene fps not 15fps:", current_fps)

    # find joints
    joint_paths = []
    for j in JOINTS:
        found = cmds.ls(j, long=True)
        if not found:
            raise RuntimeError("Missing joint: " + j)
        joint_paths.append(found[0])

    pelvis = joint_paths[0]

    # playback range
    maya_start = int(cmds.playbackOptions(q=True, min=True))
    maya_end   = int(cmds.playbackOptions(q=True, max=True))

    if maya_start != start or maya_end != end:
        print(f"Frame mismatch Maya({maya_start}-{maya_end}) CSV({start}-{end})")

    pose = []
    trans = []

    for f in range(start, end + 1):
        cmds.currentTime(f)

        frame = []
        for j in joint_paths:
            frame.append(axis_angle(local(j)))
        pose.append(frame)

        t = cmds.xform(pelvis, q=True, ws=True, t=True)
        trans.append([t[0], t[1], t[2]])

    payload = {
        "pose": pose,
        "trans": trans,
        "joint_names": JOINTS,
        "frame_start": start,
        "frame_end": end,
        "fps": FPS
    }

    out = os.path.join(os.path.dirname(fbx_path), name + ".pkl")
    with open(out, "wb") as f:
        pickle.dump(payload, f)

    print("Saved:", out)

def run():
    csv_data = load_csv()

    files = [f for f in os.listdir(FBX_FOLDER) if f.lower().endswith(".fbx")]
    files.sort()

    print("FBX count:", len(files))

    for f in files:
        path = os.path.join(FBX_FOLDER, f)
        try:
            export_fbx(path, csv_data)
        except Exception as e:
            print("ERROR:", f, e)

    print("\nALL DONE")

run()
