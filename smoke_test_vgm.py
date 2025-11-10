# smoke_test_vgm.py
import json, argparse, math
from pathlib import Path
from PIL import Image

from pathlib import Path
import re

def resolve_img_path(rel_path: str, img_root: Path) -> Path:
    # 1) normalize slashes
    rel = rel_path.replace("\\", "/").lstrip("./")

    # 2) strip a leading "images/" (case-insensitive)
    rel = re.sub(r"^images[/]+", "", rel, flags=re.IGNORECASE)

    # 3) build candidates and return the first that exists
    candidates = [
        img_root / rel,                 # VG-RS-images/12_4_101_0000045_240623.jpg
        img_root / Path(rel).name,      # VG-RS-images/<basename>
    ]
    for p in candidates:
        if p.exists():
            return p
    return candidates[0]  # fall back (caller can warn)

# --- Conversions: match your pipeline (norm_1000 ↔ px in [0, W-1]/[0, H-1]) ---
def norm1000_to_px(box_norm, W, H):
    x1, y1, x2, y2 = [float(v) for v in box_norm]
    def conv_x(x): return int(round(x * (W - 1) / 1000.0))
    def conv_y(y): return int(round(y * (H - 1) / 1000.0))
    return [conv_x(x1), conv_y(y1), conv_x(x2), conv_y(y2)]

def px_to_norm1000(box_px, W, H):
    x1, y1, x2, y2 = [float(v) for v in box_px]
    def conv_x(x): return float(round(x * 1000.0 / (W - 1), 6))
    def conv_y(y): return float(round(y * 1000.0 / (H - 1), 6))
    return [conv_x(x1), conv_y(y1), conv_x(x2), conv_y(y2)]

# --- Box utilities ---
def sanitize_box_px(box, W, H):
    x1, y1, x2, y2 = [float(v) for v in box]
    # swap if reversed
    if x2 < x1: x1, x2 = x2, x1
    if y2 < y1: y1, y2 = y2, y1
    # clip to image bounds
    x1 = max(0, min(W-1, x1)); x2 = max(0, min(W-1, x2))
    y1 = max(0, min(H-1, y1)); y2 = max(0, min(H-1, y2))
    return [int(round(x1)), int(round(y1)), int(round(x2)), int(round(y2))]

def box_area(box):
    x1, y1, x2, y2 = box
    return max(0, x2 - x1) * max(0, y2 - y1)

def roundtrip_max_abs_err_px(box_px, W, H):
    n = px_to_norm1000(box_px, W, H)
    p = norm1000_to_px(n, W, H)
    return max(abs(p[i] - int(round(box_px[i]))) for i in range(4))

# --- Main checks on your JSON predictions ---
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pred", required=True, help="path to predictions json")
    ap.add_argument("--img-root", required=True, help="root folder containing images (prefix to image_path if needed)")
    ap.add_argument("--max-rt-err", type=int, default=1, help="max allowed px error after round-trip")
    ap.add_argument("--min_area_frac", type=float, default=0.002, help="flag if area < this fraction of image")
    ap.add_argument("--max_area_frac", type=float, default=0.40, help="flag if area > this fraction of image")
    args = ap.parse_args()

    preds = json.loads(Path(args.pred).read_text(encoding="utf-8"))
    img_root = Path(args.img_root)

    total = 0
    rt_fail = 0
    swapped = 0
    clipped = 0
    tiny = 0
    huge = 0
    edge_touch = 0

    for item in preds:
        rel = item["image_path"]
        img_path = resolve_img_path(rel, img_root)
        if not img_path.exists():
            print(f"[WARN] Missing image: {img_path}")
            continue

        W, H = Image.open(img_path).size
        q = item.get("question", "")
        (x1, y1), (x2, y2) = item["result"]
        box = [x1, y1, x2, y2]
        total += 1

        # Track swap/clip
        was_swapped = (x2 < x1) or (y2 < y1)
        was_oob = (min(x1,x2) < 0 or min(y1,y2) < 0 or max(x1,x2) > W-1 or max(y1,y2) > H-1)
        if was_swapped: swapped += 1
        if was_oob: clipped += 1

        box_sane = sanitize_box_px(box, W, H)
        # Round-trip error
        err = roundtrip_max_abs_err_px(box_sane, W, H)
        if err > args.max_rt_err:
            rt_fail += 1
            print(f"[RT-FAIL] {img_path.name} | '{q}' | err={err} px | box={box_sane} (W={W}, H={H})")

        # Sanity: area & edges
        A = box_area(box_sane); Aimg = W * H
        frac = A / Aimg if Aimg else 0.0
        if frac < args.min_area_frac:
            tiny += 1
            print(f"[TINY] {img_path.name} | '{q}' | area_frac={frac:.4f} | box={box_sane}")
        if frac > args.max_area_frac:
            huge += 1
            print(f"[HUGE] {img_path.name} | '{q}' | area_frac={frac:.2f} | box={box_sane}")

        # Touching two or more edges
        touches = sum([
            box_sane[0] <= 0, box_sane[1] <= 0,
            box_sane[2] >= W-1, box_sane[3] >= H-1
        ])
        if touches >= 2:
            edge_touch += 1
            print(f"[EDGE] {img_path.name} | '{q}' | touches={touches} edges | box={box_sane}")

    print("\n=== Smoke Test Summary ===")
    print(f"Total boxes:          {total}")
    print(f"Round-trip > {args.max_rt_err}px: {rt_fail}")
    print(f"Swapped inputs:       {swapped}")
    print(f"Out-of-bounds inputs: {clipped}")
    print(f"Tiny area (<{args.min_area_frac:.3%}): {tiny}")
    print(f"Huge area (>{args.max_area_frac:.0%}): {huge}")
    print(f"Edge-touch (≥2 edges): {edge_touch}")
    print("Status:", "PASS" if (rt_fail == 0) else "CHECK WARNINGS ABOVE")

if __name__ == "__main__":
    main()
