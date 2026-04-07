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
PARENTS_17 = np.array([
    -1, 0, 0, 1, 2,
     0, 0, 5, 6, 7, 8,
     0, 0, 11, 12, 13, 14
], dtype=np.int32)


def get_parents(J: int) -> np.ndarray:
    if J == 24:
        return PARENTS_24
    if J == 17:
        return PARENTS_17
    p = -np.ones((J,), dtype=np.int32)
    if J > 1:
        p[1:] = 0
    return p


def crop_square(img, center, scale, out_res=224, bbox_scale=200.0):
    cx, cy = float(center[0]), float(center[1])
    box_size = float(scale) * float(bbox_scale)
    half = box_size * 0.5
    x1 = int(np.floor(cx - half))
    y1 = int(np.floor(cy - half))
    x2 = int(np.ceil(cx + half))
    y2 = int(np.ceil(cy + half))
    H, W = img.shape[:2]
    pad_l = max(0, -x1)
    pad_t = max(0, -y1)
    pad_r = max(0, x2 - W)
    pad_b = max(0, y2 - H)
    img_pad = img
    if pad_l or pad_t or pad_r or pad_b:
        img_pad = cv2.copyMakeBorder(img, pad_t, pad_b, pad_l, pad_r, borderType=cv2.BORDER_CONSTANT, value=(0, 0, 0))
    x1p, y1p = x1 + pad_l, y1 + pad_t
    x2p, y2p = x2 + pad_l, y2 + pad_t
    crop = img_pad[y1p:y2p, x1p:x2p]
    if crop.size == 0:
        return None, (x1, y1, x2, y2)
    crop = cv2.resize(crop, (out_res, out_res), interpolation=cv2.INTER_LINEAR)
    return crop, (x1, y1, x2, y2)


def paste_crop(back_img, crop_img, box_xyxy):
    x1, y1, x2, y2 = box_xyxy
    H, W = back_img.shape[:2]
    bw = max(1, x2 - x1)
    bh = max(1, y2 - y1)
    crop_rs = cv2.resize(crop_img, (bw, bh), interpolation=cv2.INTER_LINEAR)
    xa1, ya1 = max(0, x1), max(0, y1)
    xa2, ya2 = min(W, x2), min(H, y2)
    if xa2 <= xa1 or ya2 <= ya1:
        return back_img
    cx1, cy1 = xa1 - x1, ya1 - y1
    cx2, cy2 = cx1 + (xa2 - xa1), cy1 + (ya2 - ya1)
    out = back_img.copy()
    out[ya1:ya2, xa1:xa2] = crop_rs[cy1:cy2, cx1:cx2]
    return out


def project_3d_to_crop_xy(j3d: np.ndarray, out_res: int, upside_down: bool = False) -> np.ndarray:
    xy = j3d[:, :2].astype(np.float32)
    xy = xy - xy.mean(axis=0, keepdims=True)
    sx = np.percentile(np.abs(xy[:, 0]), 95) + 1e-6
    sy = np.percentile(np.abs(xy[:, 1]), 95) + 1e-6
    scale = 0.45 * min(out_res / sx, out_res / sy)
    xy = xy * scale
    cx = out_res * 0.5
    cy = out_res * 0.5
    pts = np.zeros((xy.shape[0], 2), dtype=np.float32)
    pts[:, 0] = cx + xy[:, 0]
    pts[:, 1] = cy + xy[:, 1] if upside_down else cy - xy[:, 1]
    return pts


def draw_skeleton(img_bgr: np.ndarray, pts_xy: np.ndarray, parents: np.ndarray, color=(0, 255, 0), thickness=3, radius=3):
    out = img_bgr.copy()
    J = pts_xy.shape[0]
    for j in range(J):
        p = int(parents[j]) if j < len(parents) else -1
        if p < 0 or p >= J:
            continue
        x1, y1 = pts_xy[j]
        x2, y2 = pts_xy[p]
        cv2.line(out, (int(x1), int(y1)), (int(x2), int(y2)), color, thickness, cv2.LINE_AA)
    for j in range(J):
        x, y = pts_xy[j]
        cv2.circle(out, (int(x), int(y)), radius, color, -1, cv2.LINE_AA)
    return out


def make_white_skeleton_crop(pts_xy: np.ndarray, parents: np.ndarray, out_res: int, thickness: int, radius: int):
    white = np.full((out_res, out_res, 3), 255, dtype=np.uint8)
    return draw_skeleton(white, pts_xy, parents, color=(0, 0, 0), thickness=thickness, radius=radius)


def get_img_path(pred, gt, idx):
    if gt is not None and 'imgname' in gt.files:
        return str(gt['imgname'][idx])
    if 'imgname' in pred.files:
        return str(pred['imgname'][idx])
    raise ValueError('Neither gt_npz nor pred_npz contains imgname')


def get_center_scale(pred, gt, idx):
    src = pred if ('center' in pred.files and 'scale' in pred.files) else gt
    if src is None or 'center' not in src.files or 'scale' not in src.files:
        raise ValueError('Need center and scale in pred_npz or gt_npz')
    return src['center'][idx].astype(np.float32), np.float32(src['scale'][idx])


def get_pred_key(pred, pred_key=None):
    candidates = [pred_key] if pred_key else []
    candidates += ['keypoints_3d', 'pred_keypoints_3d', 'joints_3d']
    for key in candidates:
        if key and key in pred.files:
            return key
    raise ValueError(f'Could not find prediction joints key in {pred.files}')


def derive_skeleton_path(out_png: str) -> str:
    root, ext = os.path.splitext(out_png)
    return f'{root}_skeleton{ext or ".png"}'


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--frame_idx', type=int, default=0)
    ap.add_argument('--pred_npz', required=True)
    ap.add_argument('--gt_npz', default=None)
    ap.add_argument('--pred_key', default=None)
    ap.add_argument('--out_png', required=True, help='Overlay pasted back into the original image')
    ap.add_argument('--out_skeleton_png', default=None, help='White background + black skeleton output')
    ap.add_argument('--img_res', type=int, default=224)
    ap.add_argument('--bbox_scale', type=float, default=200.0)
    ap.add_argument('--pred_color', default='0,255,0')
    ap.add_argument('--thickness', type=int, default=3)
    ap.add_argument('--radius', type=int, default=3)
    ap.add_argument('--upside_down', action='store_true')
    ap.add_argument('--draw_bbox', action='store_true')
    args = ap.parse_args()

    pred = np.load(args.pred_npz, allow_pickle=True)
    gt = np.load(args.gt_npz, allow_pickle=True) if args.gt_npz else None
    idx = int(args.frame_idx)

    img_path = get_img_path(pred, gt, idx)
    img = cv2.imread(img_path)
    if img is None:
        raise FileNotFoundError(f'Could not read image: {img_path}')

    center, scale = get_center_scale(pred, gt, idx)
    joint_key = get_pred_key(pred, args.pred_key)
    j3d = pred[joint_key][idx].astype(np.float32)
    parents = get_parents(j3d.shape[0])
    pred_color = tuple(int(x) for x in args.pred_color.split(','))

    out_overlay = img.copy()
    out_skeleton = np.full_like(img, 255)

    crop, box = crop_square(img, center, scale, out_res=args.img_res, bbox_scale=args.bbox_scale)
    if crop is not None:
        pts = project_3d_to_crop_xy(j3d, out_res=args.img_res, upside_down=args.upside_down)
        crop_draw = draw_skeleton(crop, pts, parents, color=pred_color, thickness=args.thickness, radius=args.radius)
        skel_crop = make_white_skeleton_crop(pts, parents, args.img_res, args.thickness, args.radius)
        #out_overlay = paste_crop(out_overlay, crop_draw, box)
        out_skeleton = paste_crop(out_skeleton, skel_crop, box)
        if args.draw_bbox:
            x1, y1, x2, y2 = [int(v) for v in box]
            cv2.rectangle(out_overlay, (x1, y1), (x2, y2), (255, 255, 0), 2, cv2.LINE_AA)
            cv2.rectangle(out_skeleton, (x1, y1), (x2, y2), (180, 180, 180), 1, cv2.LINE_AA)

    out_skeleton_png = args.out_skeleton_png or derive_skeleton_path(args.out_png)
    os.makedirs(os.path.dirname(args.out_png) or '.', exist_ok=True)
    os.makedirs(os.path.dirname(out_skeleton_png) or '.', exist_ok=True)
    cv2.imwrite(args.out_png, out_overlay)
    cv2.imwrite(out_skeleton_png, out_skeleton)
    print(f'Saved overlay: {args.out_png}')
    print(f'Saved skeleton matte: {out_skeleton_png}')
    print(f'Used pred key: {joint_key}')


if __name__ == '__main__':
    main()
