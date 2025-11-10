# viz_vgm.py
import os, json, textwrap
from collections import defaultdict
from typing import List, Tuple
from PIL import Image
import matplotlib.pyplot as plt
import matplotlib.patches as patches

def _safe_join(image_root: str, path: str) -> str:
    if os.path.isabs(path):
        return path
    path = path.replace("\\", "/").lstrip("./")

    # NEW: if JSON paths begin with "images/", drop that folder
    parts = path.split("/", 1)
    if parts[0].lower() == "images" and len(parts) == 2:
        path = parts[1]

    return os.path.normpath(os.path.join(image_root, path))


def _clip_box(x1, y1, x2, y2, W, H):
    x1 = max(0, min(W - 1, int(x1)));  y1 = max(0, min(H - 1, int(y1)))
    x2 = max(0, min(W - 1, int(x2)));  y2 = max(0, min(H - 1, int(y2)))
    if x2 < x1: x1, x2 = x2, x1
    if y2 < y1: y1, y2 = y2, y1
    return x1, y1, x2, y2

def draw_on_ax(ax, W, H, question: str, box: List[List[int]], color: str):
    (x1, y1), (x2, y2) = box
    x1, y1, x2, y2 = _clip_box(x1, y1, x2, y2, W, H)
    rect = patches.Rectangle((x1, y1), x2 - x1, y2 - y1, linewidth=2,
                             edgecolor=color, facecolor='none')
    ax.add_patch(rect)
    label = textwrap.shorten(question, width=60, placeholder="…")
    ax.text(x1, max(0, y1 - 5), label,
            va='bottom', ha='left', fontsize=9,
            bbox=dict(boxstyle='round,pad=0.2', fc='white', alpha=0.7),
            color=color)

def show_image_with_boxes(image_path: str,
                          items: List[Tuple[str, List[List[int]]]],
                          save_path: str | None = None):
    im = Image.open(image_path).convert("RGB")
    W, H = im.size
    fig, ax = plt.subplots(figsize=(min(12, W/100), min(12, H/100)))
    ax.imshow(im)
    ax.axis("off")

    colors = plt.rcParams['axes.prop_cycle'].by_key()['color']
    for k, (q, box) in enumerate(items):
        draw_on_ax(ax, W, H, q, box, colors[k % len(colors)])

    if save_path:
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        fig.savefig(save_path, bbox_inches="tight", dpi=150)
        plt.close(fig)
    else:
        plt.show()

def show_per_question(image_path: str,
                      items: List[Tuple[str, List[List[int]]]],
                      out_dir: str):
    im = Image.open(image_path).convert("RGB")
    W, H = im.size
    os.makedirs(out_dir, exist_ok=True)
    colors = plt.rcParams['axes.prop_cycle'].by_key()['color']

    for k, (q, box) in enumerate(items):
        fig, ax = plt.subplots(figsize=(min(12, W/100), min(12, H/100)))
        ax.imshow(im)
        ax.axis("off")
        draw_on_ax(ax, W, H, q, box, colors[k % len(colors)])
        fname = f"{k:02d}.png"
        fig.savefig(os.path.join(out_dir, fname), bbox_inches="tight", dpi=150)
        plt.close(fig)

def render_from_json(pred_json: str,
                     image_root: str = ".",
                     out_dir: str = "viz",
                     mode: str = "group",   # "group" or "per_question"
                     limit: int | None = None):
    with open(pred_json, "r", encoding="utf-8") as f:
        preds = json.load(f)

    # group items by image
    groups = defaultdict(list)
    for item in (preds[:limit] if limit else preds):
        img = _safe_join(image_root, item["image_path"])
        groups[img].append((item["question"], item["result"]))

    os.makedirs(out_dir, exist_ok=True)

    for idx, (img_path, items) in enumerate(groups.items(), start=1):
        stem = os.path.splitext(os.path.basename(img_path))[0]
        if mode == "group":
            save_path = os.path.join(out_dir, f"{idx:03d}_{stem}.png")
            show_image_with_boxes(img_path, items, save_path=save_path)
            print(f"[group] wrote {save_path} with {len(items)} boxes")
        else:
            subdir = os.path.join(out_dir, f"{idx:03d}_{stem}")
            show_per_question(img_path, items, subdir)
            print(f"[per_question] wrote {subdir} ({len(items)} images)")

if __name__ == "__main__":
    # quick example:
    #render_from_json("preds.json", image_root=".", out_dir="viz_group", mode="group")
    render_from_json("vlmr1_preds_full.json", image_root="VG-RS-images", out_dir="viz_each_final", mode="per_question") 