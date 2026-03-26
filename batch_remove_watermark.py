#!/usr/bin/env python3
"""Batch remove bottom-right watermark from images.

Two modes are supported:
1) ROI mode (default): detect light gray text-like pixels in the bottom-right area.
2) Template mode: locate watermark by template matching, then inpaint with a generated mask.
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Iterable

import cv2
import numpy as np


def iter_images(input_dir: Path, patterns: Iterable[str]) -> list[Path]:
    files: list[Path] = []
    for p in patterns:
        files.extend(input_dir.glob(p))
    return sorted({f for f in files if f.is_file()})


def ensure_dir(path: Path) -> None:
    path.mkdir(parents=True, exist_ok=True)


def build_mask_from_roi(
    image: np.ndarray,
    roi_w: int,
    roi_h: int,
    sat_max: int,
    val_min: int,
    dilate: int,
) -> np.ndarray:
    h, w = image.shape[:2]
    rw = min(max(1, roi_w), w)
    rh = min(max(1, roi_h), h)

    x0 = w - rw
    y0 = h - rh

    roi = image[y0:h, x0:w]
    hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)

    # Watermark text is usually low-saturation and high-value in this dataset.
    mask_small = np.where((hsv[:, :, 1] <= sat_max) & (hsv[:, :, 2] >= val_min), 255, 0).astype(np.uint8)

    k_open = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    mask_small = cv2.morphologyEx(mask_small, cv2.MORPH_OPEN, k_open, iterations=1)

    if dilate > 0:
        k_dilate = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
        mask_small = cv2.dilate(mask_small, k_dilate, iterations=dilate)

    mask = np.zeros((h, w), dtype=np.uint8)
    mask[y0:h, x0:w] = mask_small
    return mask


def template_and_mask(template_path: Path, dilate: int) -> tuple[np.ndarray, np.ndarray]:
    tmpl = cv2.imread(str(template_path), cv2.IMREAD_UNCHANGED)
    if tmpl is None:
        raise FileNotFoundError(f"Cannot read template: {template_path}")

    if tmpl.ndim == 3 and tmpl.shape[2] == 4:
        bgr = tmpl[:, :, :3]
        alpha = tmpl[:, :, 3]
        mask = np.where(alpha > 20, 255, 0).astype(np.uint8)
    else:
        if tmpl.ndim == 2:
            bgr = cv2.cvtColor(tmpl, cv2.COLOR_GRAY2BGR)
            gray = tmpl
        else:
            bgr = tmpl
            gray = cv2.cvtColor(tmpl, cv2.COLOR_BGR2GRAY)

        _, t1 = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        t2 = cv2.bitwise_not(t1)

        # Pick the sparser side as text mask.
        if np.count_nonzero(t1) < np.count_nonzero(t2):
            mask = t1
        else:
            mask = t2

    if dilate > 0:
        k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
        mask = cv2.dilate(mask, k, iterations=dilate)

    return bgr, mask


def remove_by_template(
    image: np.ndarray,
    tmpl_bgr: np.ndarray,
    tmpl_mask: np.ndarray,
    match_threshold: float,
    search_from: float,
) -> tuple[np.ndarray, float, bool]:
    h, w = image.shape[:2]
    th, tw = tmpl_bgr.shape[:2]

    x0 = int(max(0, min(w - 1, w * search_from)))
    y0 = int(max(0, min(h - 1, h * search_from)))

    search = image[y0:h, x0:w]
    if search.shape[0] < th or search.shape[1] < tw:
        return image, 0.0, False

    search_gray = cv2.cvtColor(search, cv2.COLOR_BGR2GRAY)
    tmpl_gray = cv2.cvtColor(tmpl_bgr, cv2.COLOR_BGR2GRAY)

    res = cv2.matchTemplate(search_gray, tmpl_gray, cv2.TM_CCOEFF_NORMED)
    _, max_val, _, max_loc = cv2.minMaxLoc(res)

    if max_val < match_threshold:
        return image, float(max_val), False

    x, y = max_loc
    gx = x0 + x
    gy = y0 + y

    full_mask = np.zeros((h, w), dtype=np.uint8)
    full_mask[gy : gy + th, gx : gx + tw] = tmpl_mask

    out = cv2.inpaint(image, full_mask, 3, cv2.INPAINT_TELEA)
    return out, float(max_val), True


def process_image(
    image_path: Path,
    out_path: Path,
    mode: str,
    roi_w: int,
    roi_h: int,
    sat_max: int,
    val_min: int,
    dilate: int,
    radius: int,
    tmpl_bgr: np.ndarray | None,
    tmpl_mask: np.ndarray | None,
    threshold: float,
    search_from: float,
) -> tuple[bool, str]:
    img = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
    if img is None:
        return False, "failed to read"

    used_mode = mode

    if mode == "template" and tmpl_bgr is not None and tmpl_mask is not None:
        out, score, ok = remove_by_template(
            image=img,
            tmpl_bgr=tmpl_bgr,
            tmpl_mask=tmpl_mask,
            match_threshold=threshold,
            search_from=search_from,
        )
        if not ok:
            used_mode = "roi-fallback"
            mask = build_mask_from_roi(img, roi_w, roi_h, sat_max, val_min, dilate)
            out = cv2.inpaint(img, mask, radius, cv2.INPAINT_TELEA)
        else:
            used_mode = f"template(score={score:.3f})"
    else:
        mask = build_mask_from_roi(img, roi_w, roi_h, sat_max, val_min, dilate)
        out = cv2.inpaint(img, mask, radius, cv2.INPAINT_TELEA)

    ensure_dir(out_path.parent)
    ok = cv2.imwrite(str(out_path), out)
    if not ok:
        return False, "failed to write"

    return True, used_mode


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Batch remove watermark from images in a folder."
    )
    parser.add_argument("--input-dir", default=".", help="Input folder")
    parser.add_argument("--output-dir", default="cleaned", help="Output folder")
    parser.add_argument(
        "--patterns",
        nargs="+",
        default=["*.png", "*.jpg", "*.jpeg", "*.webp"],
        help="Glob patterns to include",
    )
    parser.add_argument(
        "--mode",
        choices=["roi", "template"],
        default="roi",
        help="roi: fixed bottom-right detection; template: README-like template matching",
    )
    parser.add_argument("--template", default="", help="Template image for template mode")

    parser.add_argument("--roi-width", type=int, default=190, help="Bottom-right ROI width")
    parser.add_argument("--roi-height", type=int, default=110, help="Bottom-right ROI height")
    parser.add_argument("--sat-max", type=int, default=55, help="Max HSV saturation in ROI mask")
    parser.add_argument("--val-min", type=int, default=115, help="Min HSV value in ROI mask")
    parser.add_argument("--dilate", type=int, default=2, help="Mask dilation iterations")
    parser.add_argument("--radius", type=int, default=3, help="Inpaint radius")

    parser.add_argument("--match-threshold", type=float, default=0.5, help="Template match score threshold")
    parser.add_argument(
        "--search-from",
        type=float,
        default=0.55,
        help="Search watermark from this normalized x/y start in template mode",
    )

    return parser.parse_args()


def main() -> int:
    args = parse_args()

    input_dir = Path(args.input_dir).expanduser().resolve()
    output_dir = Path(args.output_dir).expanduser().resolve()

    if not input_dir.exists() or not input_dir.is_dir():
        print(f"[ERR] Input directory not found: {input_dir}")
        return 2

    files = iter_images(input_dir, args.patterns)
    if not files:
        print("[ERR] No images found.")
        return 2

    tmpl_bgr = None
    tmpl_mask = None
    if args.mode == "template":
        if not args.template:
            print("[ERR] --mode template requires --template")
            return 2
        tmpl_bgr, tmpl_mask = template_and_mask(Path(args.template), args.dilate)

    ensure_dir(output_dir)

    ok_count = 0
    for fp in files:
        out_path = output_dir / fp.name
        ok, detail = process_image(
            image_path=fp,
            out_path=out_path,
            mode=args.mode,
            roi_w=args.roi_width,
            roi_h=args.roi_height,
            sat_max=args.sat_max,
            val_min=args.val_min,
            dilate=args.dilate,
            radius=args.radius,
            tmpl_bgr=tmpl_bgr,
            tmpl_mask=tmpl_mask,
            threshold=args.match_threshold,
            search_from=args.search_from,
        )
        if ok:
            ok_count += 1
            print(f"[OK ] {fp.name} -> {out_path.name} ({detail})")
        else:
            print(f"[ERR] {fp.name}: {detail}")

    print(f"Done: {ok_count}/{len(files)}")
    return 0 if ok_count == len(files) else 1


if __name__ == "__main__":
    raise SystemExit(main())
