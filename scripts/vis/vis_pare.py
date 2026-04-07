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
        img_pad = cv2.copyMakeBorder(
            img, pad_t, pad_b, pad_l, pad_r,
            borderType=cv2.BORDER_CONSTANT,
            value=(0, 0, 0),
        )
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


def make_white_skeleton_crop(pts_xy: np.ndarray, out_res: int, thickness: int, radius: int):
    white = np.full((out_res, out_res, 3), 255, dtype=np.uint8)
    return draw_skeleton(white, pts_xy, color=(0, 0, 0), thickness=thickness, radius=radius)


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


def get_pred_joints(pred, pred_key=None):
    candidates = [pred_key] if pred_key else []
    candidates += ['pred_keypoints_3d', 'keypoints_3d', 'joints_3d']
    for key in candidates:
        if key and key in pred.files:
            return key
    raise ValueError(f'Could not find prediction joints key in {pred.files}')


def derive_skeleton_path(out_png: str) -> str:
    root, ext = os.path.splitext(out_png)
    return f'{root}_skeleton{ext or ".png"}'


def derive_frame_output_path(base_path: str, idx: int) -> str:
    root, ext = os.path.splitext(base_path)
    ext = ext or '.png'
    return f'{root}_{idx:06d}{ext}'


def get_num_frames(pred, gt, joint_key: str) -> int:
    candidates = []
    if joint_key in pred.files:
        candidates.append(len(pred[joint_key]))
    if 'imgname' in pred.files:
        candidates.append(len(pred['imgname']))
    if gt is not None and 'imgname' in gt.files:
        candidates.append(len(gt['imgname']))
    if 'center' in pred.files:
        candidates.append(len(pred['center']))
    if gt is not None and 'center' in gt.files:
        candidates.append(len(gt['center']))
    if not candidates:
        raise ValueError('Could not infer number of frames from inputs')
    return min(candidates)


def process_frame(pred, gt, idx, joint_key, args, pred_color):
    img_path = get_img_path(pred, gt, idx)
    img = cv2.imread(img_path)
    if img is None:
        raise FileNotFoundError(f'Could not read image for frame {idx}: {img_path}')

    center, scale = get_center_scale(pred, gt, idx)
    j3d = pred[joint_key][idx].astype(np.float32)

    out_overlay = img.copy()
    out_skeleton = np.full_like(img, 255)

    crop, box = crop_square(img, center, scale, out_res=args.img_res, bbox_scale=args.bbox_scale)
    if crop is not None:
        pts = project_3d_to_crop_xy(j3d, out_res=args.img_res, upside_down=args.upside_down)
        crop_draw = draw_skeleton(crop, pts, color=pred_color, thickness=args.thickness, radius=args.radius)
        skel_crop = make_white_skeleton_crop(pts, args.img_res, args.thickness, args.radius)
        if not args.skeleton_only:
            out_overlay = paste_crop(out_overlay, crop_draw, box)
        out_skeleton = paste_crop(out_skeleton, skel_crop, box)
        if args.draw_bbox:
            x1, y1, x2, y2 = [int(v) for v in box]
            cv2.rectangle(out_overlay, (x1, y1), (x2, y2), (255, 255, 0), 2, cv2.LINE_AA)
            cv2.rectangle(out_skeleton, (x1, y1), (x2, y2), (180, 180, 180), 1, cv2.LINE_AA)

    return out_overlay, out_skeleton, img_path


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--frame_idx', type=int, default=0, help='Single frame index to render when --all_frames is not set')
    ap.add_argument('--all_frames', action='store_true', help='Render every available frame')
    ap.add_argument('--start_idx', type=int, default=0, help='Start frame index for --all_frames')
    ap.add_argument('--end_idx', type=int, default=None, help='Exclusive end frame index for --all_frames')
    ap.add_argument('--gt_npz', default=None, help='NPZ with imgname, center, scale (recommended)')
    ap.add_argument('--pred_npz', required=True)
    ap.add_argument('--pred_key', default=None, help='Optional prediction key override')
    ap.add_argument('--out_png', required=True, help='Base output PNG path. For --all_frames, numbered files are written.')
    ap.add_argument('--out_skeleton_png', default=None, help='Base skeleton output path. For --all_frames, numbered files are written.')
    ap.add_argument('--img_res', type=int, default=224)
    ap.add_argument('--bbox_scale', type=float, default=200.0)
    ap.add_argument('--pred_color', default='0,255,0')
    ap.add_argument('--thickness', type=int, default=3)
    ap.add_argument('--radius', type=int, default=3)
    ap.add_argument('--upside_down', action='store_true')
    ap.add_argument('--draw_bbox', action='store_true')
    ap.add_argument('--skeleton_only', action='store_true', help='Keep overlay image unchanged and only write skeleton matte')
    args = ap.parse_args()

    pred = np.load(args.pred_npz, allow_pickle=True)
    gt = np.load(args.gt_npz, allow_pickle=True) if args.gt_npz else None
    joint_key = get_pred_joints(pred, args.pred_key)
    pred_color = tuple(int(x) for x in args.pred_color.split(','))

    base_skeleton_path = args.out_skeleton_png or derive_skeleton_path(args.out_png)
    os.makedirs(os.path.dirname(args.out_png) or '.', exist_ok=True)
    os.makedirs(os.path.dirname(base_skeleton_path) or '.', exist_ok=True)

    if args.all_frames:
        num_frames = get_num_frames(pred, gt, joint_key)
        start_idx = max(0, int(args.start_idx))
        end_idx = num_frames if args.end_idx is None else min(int(args.end_idx), num_frames)
        if start_idx >= end_idx:
            raise ValueError(f'Invalid frame range: start_idx={start_idx}, end_idx={end_idx}, num_frames={num_frames}')
        print(f'Rendering frames [{start_idx}, {end_idx}) out of {num_frames} total using pred key: {joint_key}')
        for idx in range(start_idx, end_idx):
            out_overlay, out_skeleton, img_path = process_frame(pred, gt, idx, joint_key, args, pred_color)
            out_png = derive_frame_output_path(args.out_png, idx)
            out_skeleton_png = derive_frame_output_path(base_skeleton_path, idx)
            cv2.imwrite(out_png, out_overlay)
            cv2.imwrite(out_skeleton_png, out_skeleton)
            print(f'[{idx}] image={img_path}')
            print(f'[{idx}] saved overlay: {out_png}')
            print(f'[{idx}] saved skeleton matte: {out_skeleton_png}')
    else:
        idx = int(args.frame_idx)
        out_overlay, out_skeleton, img_path = process_frame(pred, gt, idx, joint_key, args, pred_color)
        out_skeleton_png = base_skeleton_path
        cv2.imwrite(args.out_png, out_overlay)
        cv2.imwrite(out_skeleton_png, out_skeleton)
        print(f'image={img_path}')
        print(f'Saved overlay: {args.out_png}')
        print(f'Saved skeleton matte: {out_skeleton_png}')
        print(f'Used pred key: {joint_key}')


if __name__ == '__main__':
    main()
