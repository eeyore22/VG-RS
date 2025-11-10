import argparse
import random
from pathlib import Path

import numpy as np
import os, cv2
from transformers import Qwen2_5_VLForConditionalGeneration, AutoTokenizer, AutoProcessor
from qwen_vl_utils import process_vision_info
import torch
import ast
import json
from tqdm import tqdm  # NEW

def get_args_parser():
    parser = argparse.ArgumentParser('Visual grounding', add_help=False)

    parser.add_argument('--seed', default=42, type=int)
    parser.add_argument('--batch_size', default=8, type=int)
    parser.add_argument('--model_dir', default=r'/root/models/Qwen2.5-VL-3B-Instruct/')
    parser.add_argument('--json_path', default='./VG-RS-question.json')
    parser.add_argument('--json_save_path', default='./predict_grounding_full_3b.json')

    # optional subset testing
    parser.add_argument('--limit', type=int, default=None)
    parser.add_argument('--subset_ratio', type=float, default=None)
    parser.add_argument('--shuffle', action='store_true')
    return parser

def parse_json(json_output):
    lines = json_output.splitlines()
    for i, line in enumerate(lines):
        if line == "```json":
            json_output = "\n".join(lines[i+1:])
            json_output = json_output.split("```")[0]
            break
    return json_output

def read_json_and_extract_fields(file_path='VG-RS-question.json'):
    with open(file_path, 'r', encoding='utf-8') as file:
        data = json.load(file)
    return data

def maybe_take_subset(items, limit=None, subset_ratio=None, shuffle=False, seed=42):
    if shuffle:
        rng = random.Random(seed)
        rng.shuffle(items)
    if limit is not None and limit > 0:
        return items[:limit]
    if subset_ratio is not None and 0 < subset_ratio < 1:
        k = max(1, int(len(items) * subset_ratio))
        return items[:k]
    return items

import re

_NUM = r"[-+]?\d*\.?\d+(?:[eE][-+]?\d+)?"
_BOX_RE = re.compile(rf"\[\s*({_NUM})\s*,\s*({_NUM})\s*,\s*({_NUM})\s*,\s*({_NUM})\s*\]")

def _to_float4(xs):
    try:
        v = [float(t) for t in xs]
        return v if len(v) == 4 else None
    except Exception:
        return None

def extract_first_bbox(text):
    s = text.strip()
    # strict JSON
    try:
        j = json.loads(s)
        if isinstance(j, dict) and "bbox_2d" in j:
            b = _to_float4(j["bbox_2d"]);  return b
        if isinstance(j, list):
            b = _to_float4(j);             return b or None
            # list of dicts
    except Exception:
        pass
    # python literal
    try:
        lit = ast.literal_eval(s)
        if isinstance(lit, dict) and "bbox_2d" in lit:
            b = _to_float4(lit["bbox_2d"]); return b
        if isinstance(lit, list):
            b = _to_float4(lit)
            if b: return b
            for it in lit:
                if isinstance(it, dict) and "bbox_2d" in it:
                    b = _to_float4(it["bbox_2d"])
                    if b: return b
    except Exception:
        pass
    # regex fallback
    m = _BOX_RE.search(s)
    return _to_float4(m.groups()) if m else None

def order_and_clamp(box, w=None, h=None):
    x1,y1,x2,y2 = box
    if x1 > x2: x1,x2 = x2,x1
    if y1 > y2: y1,y2 = y2,y1
    if w is not None and h is not None:
        x1 = max(0.0, min(x1, w-1)); x2 = max(0.0, min(x2, w-1))
        y1 = max(0.0, min(y1, h-1)); y2 = max(0.0, min(y2, h-1))
    return [x1,y1,x2,y2]

def main(args):
    model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
        args.model_dir, torch_dtype=torch.float16,
        attn_implementation="sdpa", device_map="auto"
    )
    model.generation_config.do_sample = False
    model.generation_config.temperature = 0.0

    seed = args.seed
    torch.manual_seed(seed)
    np.random.seed(seed)
    random.seed(seed)

    img_path = r'./VG-RS-images/'
    data_infer = read_json_and_extract_fields(args.json_path)
    data_infer = maybe_take_subset(
        data_infer, limit=args.limit, subset_ratio=args.subset_ratio,
        shuffle=args.shuffle, seed=args.seed
    )

    batch_size = args.batch_size
    #max_pixels = 2560 * 2560
    max_pixels = 1024 * 1024
    processor = AutoProcessor.from_pretrained(args.model_dir, max_pixels=max_pixels)

    content_list = []
    n = len(data_infer)
    num_batches = (n + batch_size - 1) // batch_size

    # --- tqdm progress bar for batches ---
    for i in tqdm(range(num_batches), desc="Processing batches", unit="batch"):
        messages_list = []
        text_query_list = []
        image_name_list = []

        start = i * batch_size
        end = min(start + batch_size, n)
        cur_bs = end - start

        for i_batch in range(cur_bs):
            item = data_infer[start + i_batch]
            raw_path = item.get('image_path', '').replace('\\', '/')
            if 'images/' in raw_path:
                image_name = raw_path.split('images/')[-1]
            else:
                image_name = os.path.basename(raw_path)
            image_name_list.append(image_name)

            text_query = item.get('question')
            text_query_list.append(text_query)
            image_path = os.path.join(img_path, image_name)
            if not os.path.exists(image_path):
                print(f"[WARN] image not found: {image_path}")
                continue

            messages = [
                {
                    "role": "user",
                    "content": [
                        {"type": "image", "image": image_path},
                        {"type": "text",
                         "text": "Please provide the bounding box coordinate of the region this sentence describes: {} and output it in JSON format".format(text_query)
                         },
                    ],
                }
            ]
            messages_list.append(messages)

        texts = [
            processor.apply_chat_template(msg, tokenize=False, add_generation_prompt=True)
            for msg in messages_list
        ]
        image_inputs, video_inputs = process_vision_info(messages_list)
        inputs = processor(
            text=texts,
            images=image_inputs,
            videos=video_inputs,
            padding=True,
            return_tensors="pt",
            padding_side='left',
        )
        inputs = {k: (v.to(model.device) if hasattr(v, 'to') else v) for k, v in inputs.items()}

        generated_ids = model.generate(**inputs, max_new_tokens=96, do_sample=False, temperature=0.0)
        generated_ids_trimmed = [
            out_ids[len(in_ids):] for in_ids, out_ids in zip(inputs['input_ids'], generated_ids)
        ]
        output_text = processor.batch_decode(
            generated_ids_trimmed, skip_special_tokens=True, clean_up_tokenization_spaces=False
        )
        if start == 0 and i_batch == 0:
            print("[DEBUG] model output sample:", output_text[0][:300])


        for i_batch in range(cur_bs):
            # Get model text and strip ```json fences if present
            raw = parse_json(output_text[i_batch])  # keep your fence-stripper
            bbox = extract_first_bbox(raw)
            if bbox is None:
                print(f"[WARN] no bbox parsed; raw head: {raw[:120]}")
                continue

            # optional: clamp using real image size
            im = cv2.imread(image_path)
            h = w = None
            if im is not None:
                h, w = im.shape[:2]
            bbox = order_and_clamp(bbox, w, h)

            content = {
                "image_path": data_infer[start + i_batch].get('image_path', ''),
                "question": text_query_list[i_batch],
                "result": [[bbox[0], bbox[1]], [bbox[2], bbox[3]]],
            }
            content_list.append(content)



    with open(args.json_save_path, 'w', encoding='utf-8') as f:
        json.dump(content_list, f, ensure_ascii=False, indent=2)

if __name__ == '__main__':
    parser = argparse.ArgumentParser('Infer result', parents=[get_args_parser()])
    args = parser.parse_args()
    main(args)
