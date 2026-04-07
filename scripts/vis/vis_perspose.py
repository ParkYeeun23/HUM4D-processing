#!/usr/bin/env python3
import os
import argparse
import numpy as np
import cv2

PARENTS_24 = np.array([
    -1, 0, 0, 0,
     1, 2, 3,
     4, 5, 6,
     7, 8, 9,
    12, 12, 12,
    13, 14,
    16, 17,
    18, 19,
    20, 21
], dtype=np.int32)


def project_joints3d_to_bbox_xy(j3d: np.ndarray, bbox_xyxy: np.ndarray, upside_down: bool = False) -> np.ndarray:
    x1, y1, x2, y2 = bbox_xyxy.astype(np.float32)
    bw = max(1.0, x2 - x1)
    bh = max(1.0, y2 - y1)
    xy = j3d[:, :2].astype(np.float32)
    xy = xy - xy.mean(axis=0, keepdims=True)
    sx = np.percentile(np.abs(xy[:, 0]), 95) + 1e-6
    sy = np.percentile(np.abs(xy[:, 1]), 95) + 1e-6
    scale = 0.45 * min(bw / sx, bh / sy)
    xy = xy * scale
    cx = x1 + bw * 0.5
    cy = y1 + bh * 0.5
    pts = np.zeros((xy.shape[0], 2), dtype=np.float32)
    pts[:, 0] = cx + xy[:, 0]
    pts[:, 1] = cy + xy[:, 1] if upside_down else cy - xy[:, 1]
    return pts


def center_scale_to_bbox(center: np.ndarray, scale: np.ndarray, bbox_scale: float = 200.0) -> np.ndarray:
    center = center.astype(np.float32)
    s = float(scale)
    box_size = s * float(bbox_scale)
    half = box_size * 0.5
    return np.array([
        center[0] - half,
        center[1] - half,
        center[0] + half,
        center[1] + half,
    ], dtype=np.float32)


def draw_skeleton(img_bgr: np.ndarray, pts_xy: np.ndarray, color=(0, 255, 0), thickness=3, radius=3):
    out = img_bgr.copy()
    J = pts_xy.shape[0]
    for j in range(J):
        p = int(PARENTS_24[j]) if j < len(PARENTS_24) else -1
        if p < 0 or p >= J:
            continue
        x1, y1 = pts_xy[j]
        x2, y2 = pts_xy[p]
        cv2.line(out, (int(x1), int(y1)), (int(x2), int(y2)), color, thickness, cv2.LINE_AA)
    for j in range(J):
        x, y = pts_xy[j]
        cv2.circle(out, (int(x), int(y)), radius, color, -1, cv2.LINE_AA)
    return out


def get_bbox(gt, pred, idx, bbox_scale):
    if gt is not None and 'bbox_xyxy' in gt.files:
        return gt['bbox_xyxy'][idx].astype(np.float32)
    src = gt if (gt is not None and 'center' in gt.files and 'scale' in gt.files) else pred
    if src is None or 'center' not in src.files or 'scale' not in src.files:
        raise ValueError('Need bbox_xyxy or center/scale in gt_npz/pred_npz')
    return center_scale_to_bbox(src['center'][idx], src['scale'][idx], bbox_scale=bbox_scale)


def get_img_path(gt, pred, idx):
    if gt is not None and 'imgname' in gt.files:
        return str(gt['imgname'][idx])
    if 'imgname' in pred.files:
        return str(pred['imgname'][idx])
    raise ValueError('Neither gt_npz nor pred_npz contains imgname')


def get_pred_key(pred, pred_key=None):
    candidates = [pred_key] if pred_key else []
    candidates += ['pred_keypoints_3d', 'keypoints_3d', 'joints_3d']
    for key in candidates:
        if key and key in pred.files:
            return key
    raise ValueError(f'Could not find prediction joints key in {pred.files}')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--frame_idx', type=int, default=0)
    ap.add_argument('--gt_npz', default=None, help='NPZ with imgname and bbox_xyxy or center/scale')
    ap.add_argument('--pred_npz', required=True)
    ap.add_argument('--pred_key', default=None)
    ap.add_argument('--out_png', required=True)
    ap.add_argument('--bbox_scale', type=float, default=200.0)
    ap.add_argument('--pred_color', default='0,255,0')
    ap.add_argument('--thickness', type=int, default=3)
    ap.add_argument('--radius', type=int, default=3)
    ap.add_argument('--upside_down', action='store_true')
    args = ap.parse_args()

    gt = np.load(args.gt_npz, allow_pickle=True) if args.gt_npz else None
    pred = np.load(args.pred_npz, allow_pickle=True)
    idx = int(args.frame_idx)

    img_path = get_img_path(gt, pred, idx)
    img = cv2.imread(img_path)
    if img is None:
        raise FileNotFoundError(f'Could not read image: {img_path}')

    bbox_xyxy = get_bbox(gt, pred, idx, args.bbox_scale)
    joint_key = get_pred_key(pred, args.pred_key)
    j3d = pred[joint_key][idx].astype(np.float32)
    pred_color = tuple(int(x) for x in args.pred_color.split(','))

    pts_pred = project_joints3d_to_bbox_xy(j3d, bbox_xyxy, upside_down=args.upside_down)
    out = draw_skeleton(img, pts_pred, color=pred_color, thickness=args.thickness, radius=args.radius)

    os.makedirs(os.path.dirname(args.out_png) or '.', exist_ok=True)
    cv2.imwrite(args.out_png, out)
    print(f'Saved: {args.out_png}')
    print(f'Used pred key: {joint_key}')


if __name__ == '__main__':
    main()
