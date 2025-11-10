# test_vlmr1_lens_batch_inference_ddp.py
import argparse, json, os, re, sys
from typing import List, Dict, Any, Callable, Optional
from PIL import Image
from tqdm import tqdm

import torch
import torch.distributed as dist
from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration


# ----------------------------
# CLI
# ----------------------------
def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--model_id", type=str, default="omlab/Qwen2.5VL-3B-VLM-R1-REC-500steps",
                   help="HF model id or local path. VLM-R1 REC ckpt by default.")
    p.add_argument("--json_path", type=str, required=True, help="VG-RS-question.json or subset json")
    p.add_argument("--json_save_path", type=str, default="./predict_vlmr1_rec_3b.json")
    p.add_argument("--image_root", type=str, default=".", help="Prepends this to each image_path if relative.")
    p.add_argument("--batch_size", type=int, default=1, help="Per-process microbatch; 1 is safest for VRAM.")
    p.add_argument("--precision", type=str, choices=["bf16", "fp16", "fp32"], default="bf16")
    p.add_argument("--min_pixels", type=int, default=224*224, help="Qwen2.5-VL processor min_pixels")
    p.add_argument("--max_pixels", type=int, default=2048*2048, help="Qwen2.5-VL processor max_pixels")
    p.add_argument("--max_new_tokens", type=int, default=64)

    # Debug controls
    p.add_argument("--debug_dir", type=str, default="",
                   help="If set, dumps raw model outputs/prompts per sample.")
    p.add_argument("--debug_limit", type=int, default=50,
                   help="Max number of raw outputs to dump per rank when --debug_dir is set.")
    p.add_argument("--debug_dump_prompt", action="store_true",
                   help="Also dump the prompt used (and chat text) per sample.")
    p.add_argument("--verbose", action="store_true",
                   help="Print verbose per-sample logs to stdout.")
    p.add_argument("--fewshot", action="store_true",
                   help="Enable a tiny in-prompt example to stabilize JSON output.")
    return p.parse_args()


# ----------------------------
# Prompt templates (sentinels)
# ----------------------------
PROMPT_TEMPLATE_STRICT = (
    "You are a visual grounding model. Localize ONLY the region referred to by the phrase.\n"
    "PHRASE: \"{phrase}\"\n"
    "Respond with exactly this JSON wrapped in <bbox> and </bbox> and nothing else:\n"
    "<bbox>{\"bbox_2d\": [x_min, y_min, x_max, y_max], \"bbox_type\": \"norm_1000\"}</bbox>\n"
    "Constraints: 0 <= x_min,y_min,x_max,y_max <= 1000 and x_min < x_max and y_min < y_max."
)

PROMPT_TEMPLATE_SIMPLE = (
    "Return ONLY four numbers for a single bounding box normalized to 0..1000, inside <bbox>...</bbox> as a JSON array. No extra text.\n"
    "Constraints: 0 <= x_min,y_min,x_max,y_max <= 1000 and x_min < x_max and y_min < y_max.\n"
    "PHRASE: \"{phrase}\"\n"
    "<bbox>[x_min, y_min, x_max, y_max]</bbox>"
)

PROMPT_FEWSHOT = (
    "You are a visual grounding model. Return ONLY a JSON object for ONE box.\n"
    "Constraints: 0 <= x_min,y_min,x_max,y_max <= 1000 and x_min < x_max and y_min < y_max.\n"
    "Example:\n"
    "Phrase: \"the red mug\"\n"
    "{\"bbox_2d\": [120, 310, 215, 405], \"bbox_type\": \"norm_1000\"}\n"
    "---\n"
    "Now do this phrase:\n"
    "Phrase: \"{phrase}\"\n"
    "Return strictly:\n"
    "{\"bbox_2d\": [x_min, y_min, x_max, y_max], \"bbox_type\": \"norm_1000\"}\n"
    "No explanations; no extra text."
)


# ----------------------------
# Logging helpers
# ----------------------------
def log_print(rank: int, enabled: bool, msg: str):
    if enabled:
        print(f"[rank{rank}] {msg}", flush=True)


def write_text(path: str, text: str):
    # Safe write with UTF-8
    with open(path, "w", encoding="utf-8") as f:
        f.write(text)


# ----------------------------
# Parsing with detailed logging
# ----------------------------
# Lenient JSON/array parser (now supports optional logging)
def _extract_json(text: str, log=None) -> Dict[str, Any]:
    if log is None:
        log = lambda *_args, **_kwargs: None  # no-op

    def _btype_from_vals(vals):
        m = max(vals)
        if m <= 1.5:
            return "norm_1"
        if m <= 1005:
            return "norm_1000"
        return "real"

    # --- 0) Prefer LAST sentinel block <bbox>...</bbox> ---
    try:
        blocks = re.findall(r"<bbox>\s*(.*?)\s*</bbox>", text, re.S)
        if blocks:
            content = blocks[-1].strip()
            # JSON object?
            if content.startswith("{"):
                try:
                    obj = json.loads(content)
                    if isinstance(obj, dict) and "bbox_2d" in obj:
                        log("parse: object in sentinel")
                        return obj
                except Exception as e:
                    log(f"parse: object in sentinel failed: {e}")
            # JSON array?
            if content.startswith("["):
                try:
                    arr = json.loads(content)
                    if isinstance(arr, list) and len(arr) >= 4:
                        vals = [float(x) for x in arr[:4]]
                        bt = _btype_from_vals(vals)
                        log("parse: array in sentinel")
                        return {"bbox_2d": vals, "bbox_type": bt}
                except Exception as e:
                    log(f"parse: array in sentinel failed: {e}")
            # 4 numbers inside the block?
            m = re.search(
                r"\[\s*(-?\d+(?:\.\d+)?)\s*,\s*(-?\d+(?:\.\d+)?)\s*,\s*(-?\d+(?:\.\d+)?)\s*,\s*(-?\d+(?:\.\d+)?)\s*\]",
                content,
            )
            if m:
                vals = [float(x) for x in m.groups()]
                bt = _btype_from_vals(vals)
                log("parse: bracketed 4-tuple in sentinel")
                return {"bbox_2d": vals, "bbox_type": bt}
    except Exception as e:
        log(f"parse: sentinel handling failed: {e}")

    # --- 1) JSON object anywhere with bbox_2d ---
    try:
        m = re.search(r"\{[^{}]*bbox_2d[^{}]*\}", text, re.S)
        if m:
            obj = json.loads(m.group(0))
            if isinstance(obj, dict) and "bbox_2d" in obj:
                log("parse: object with bbox_2d in free text")
                return obj
    except Exception as e:
        log(f"parse: object-with-bbox_2d failed: {e}")

    # --- 2) Pure arrays [x1,y1,x2,y2] — use LAST ---
    try:
        arrays = re.findall(
            r"\[\s*(-?\d+(?:\.\d+)?)\s*,\s*(-?\d+(?:\.\d+)?)\s*,\s*(-?\d+(?:\.\d+)?)\s*,\s*(-?\d+(?:\.\d+)?)\s*\]",
            text,
        )
        if arrays:
            nums = [float(x) for x in arrays[-1]]
            bt = _btype_from_vals(nums)
            log("parse: bare array in free text")
            return {"bbox_2d": nums, "bbox_type": bt}
    except Exception as e:
        log(f"parse: bare-array failed: {e}")

    # --- 3) Fallback: any 4 numbers in order ---
    try:
        nums = [float(x) for x in re.findall(r"[-+]?\d*\.?\d+", text)]
        if len(nums) >= 4:
            vals = nums[:4]
            bt = _btype_from_vals(vals)
            log("parse: picked first 4 numbers")
            return {"bbox_2d": vals, "bbox_type": bt}
    except Exception as e:
        log(f"parse: numeric-fallback failed: {e}")

    log("parse: no usable numbers found")
    return {}


# ----------------------------
# Path + geometry helpers
# ----------------------------
def _safe_join(image_root: str, path: str) -> str:
    if os.path.isabs(path):
        return path
    rel = path.replace("\\", "/").lstrip("./")
    if rel.startswith("images/"):
        rel = rel[len("images/"):]
    return os.path.normpath(os.path.join(image_root, rel))


def _to_pixels(bbox: List[float], bbox_type: str, width: int, height: int, *, min_size: int = 4) -> List[int]:
    vals = [float(v) for v in bbox[:4]]
    typ = (bbox_type or "").lower()
    max_dim = max(width, height)

    def _clip(v, lo, hi): 
        return max(lo, min(hi, v))

    # Decide how to interpret the numbers
    if typ in ["norm_1000", "norm1000", "normalized_1000"]:
        # If numbers are out of [0,1000], they may actually be pixels or just bad norms.
        if (min(vals) < 0.0) or (max(vals) > 1000.0):
            # Heuristic: if they look like plausible pixels, treat as real.
            if max(vals) <= max_dim * 1.1:
                typ = "real"
            else:
                # Otherwise, rescale to fit 0..1000 and clamp.
                M = max(vals)
                scale = 1000.0 / M if M > 0 else 1.0
                vals = [ _clip(v * scale, 0.0, 1000.0) for v in vals ]
        if typ in ["norm_1000", "norm1000", "normalized_1000"]:
            # Convert normalized-1000 -> pixels
            x1, y1, x2, y2 = vals
            x1, x2 = (x1 / 1000.0) * width, (x2 / 1000.0) * width
            y1, y2 = (y1 / 1000.0) * height, (y2 / 1000.0) * height
        else:
            # Fell through to "real"
            x1, y1, x2, y2 = vals

    elif typ in ["norm_1", "normalized", "norm1"]:
        x1, y1, x2, y2 = vals
        x1, x2 = x1 * width, x2 * width
        y1, y2 = y1 * height, y2 * height

    else:
        # Assume pixels
        x1, y1, x2, y2 = vals

    # Order, clip to image
    if x2 < x1: x1, x2 = x2, x1
    if y2 < y1: y1, y2 = y2, y1
    x1 = _clip(x1, 0, width  - 1)
    x2 = _clip(x2, 0, width  - 1)
    y1 = _clip(y1, 0, height - 1)
    y2 = _clip(y2, 0, height - 1)

    # Enforce a tiny minimum size to avoid 1-pixel slivers after clipping
    if (x2 - x1) < min_size:
        cx = (x1 + x2) / 2.0
        x1 = _clip(cx - min_size / 2.0, 0, width  - 1)
        x2 = _clip(cx + min_size / 2.0, 0, width  - 1)
    if (y2 - y1) < min_size:
        cy = (y1 + y2) / 2.0
        y1 = _clip(cy - min_size / 2.0, 0, height - 1)
        y2 = _clip(cy + min_size / 2.0, 0, height - 1)

    # Integers at the end
    return [int(round(x1)), int(round(y1)), int(round(x2)), int(round(y2))]

# ----------------------------
# DDP init
# ----------------------------
def ddp_init():
    if "RANK" in os.environ and "WORLD_SIZE" in os.environ:
        dist.init_process_group("nccl")
        rank = dist.get_rank()
        world = dist.get_world_size()
        local_rank = int(os.environ.get("LOCAL_RANK", 0))
    else:
        rank, world, local_rank = 0, 1, 0
    torch.cuda.set_device(local_rank if torch.cuda.is_available() else 0)
    return rank, world, local_rank


def shard(indices, rank, world):
    return indices[rank::world]


# ----------------------------
# Build inference function (with detailed logging)
# ----------------------------
def build_infer_fns(args, model, processor, device, torch_dtype, rank: int):
    model.eval()

    def make_chat(prompt: str, image: Image.Image):
        return [{
            "role": "user",
            "content": [
                {"type": "image", "image": image},
                {"type": "text",  "text": prompt}
            ]
        }]

    @torch.no_grad()
    def infer_once(image: Image.Image, phrase: str, max_new_tokens: int, simple: bool, sample_idx: int) -> str:
        # 1) Build prompt safely
        base = PROMPT_TEMPLATE_SIMPLE if simple else (PROMPT_FEWSHOT if args.fewshot else PROMPT_TEMPLATE_STRICT)
        prompt = base.replace("{phrase}", phrase)

        # 2) Pack chat
        chat = make_chat(prompt, image)
        chat_text = processor.apply_chat_template(chat, add_generation_prompt=True, tokenize=False)

        # 2b) Prepare inputs (single-sample; avoid list-batching quirks)
        inputs = processor(text=chat_text, images=image, return_tensors="pt")
        inputs = {k: (v.to(device) if isinstance(v, torch.Tensor) else v) for k, v in inputs.items()}

        # 3) Deterministic generation + terminators (Qwen)
        gen_kwargs = {
            "max_new_tokens": max_new_tokens,
            "do_sample": False,
            "temperature": 0.0,
            "num_beams": 1,
            "use_cache": True,
        }
        tok = getattr(processor, "tokenizer", None)
        if tok is not None:
            terminators = []
            if hasattr(tok, "im_end_id") and tok.im_end_id is not None:
                terminators.append(int(tok.im_end_id))
            eos = getattr(tok, "eos_token_id", None)
            if eos is not None:
                if isinstance(eos, (list, tuple)):
                    terminators.extend(int(x) for x in eos)
                else:
                    terminators.append(int(eos))
            if terminators:
                # unique while preserving order
                gen_kwargs["eos_token_id"] = list(dict.fromkeys(terminators))
            pad_id = getattr(tok, "pad_token_id", None) or getattr(tok, "eos_token_id", None)
            if pad_id is not None:
                gen_kwargs["pad_token_id"] = int(pad_id)

        # 4) AMP if requested
        use_amp = torch_dtype in (torch.float16, torch.bfloat16)
        amp_dtype = torch.bfloat16 if torch_dtype == torch.bfloat16 else torch.float16
        ctx = torch.amp.autocast("cuda", dtype=amp_dtype) if use_amp else torch.no_grad()

        # ---- DEBUG PRE-GEN ----
        if args.verbose:
            log_print(rank, True, f"[idx{sample_idx}] prompt_type={'SIMPLE' if simple else ('FEWSHOT' if args.fewshot else 'STRICT')}")
            log_print(rank, True, f"[idx{sample_idx}] prompt[0:180]: {prompt[:180].replace(chr(10),' ')}{'...' if len(prompt)>180 else ''}")
            log_print(rank, True, f"[idx{sample_idx}] chat_text[0:180]: {chat_text[:180].replace(chr(10),' ')}{'...' if len(chat_text)>180 else ''}")
            pv = inputs.get("pixel_values", None)
            ii = inputs.get("input_ids", None)
            if pv is not None:
                log_print(rank, True, f"[idx{sample_idx}] pixel_values.shape={tuple(pv.shape)} dtype={pv.dtype}")
            if ii is not None:
                log_print(rank, True, f"[idx{sample_idx}] input_ids.len={int(ii.numel())}")
            if tok is not None:
                log_print(rank, True, f"[idx{sample_idx}] terminators={gen_kwargs.get('eos_token_id', None)} pad={gen_kwargs.get('pad_token_id', None)}")

        # 5) Generate
        with ctx:
            out_ids = model.generate(**inputs, **gen_kwargs)

        # --- NEW: decode both full and generated-only text for debugging ---
        input_len = inputs["input_ids"].shape[-1]
        gen_ids = out_ids[:, input_len:]  # only new tokens
        txt_full = processor.batch_decode(out_ids, skip_special_tokens=True)[0]
        txt_gen  = processor.batch_decode(gen_ids,  skip_special_tokens=True)[0]

        # ---- DEBUG POST-GEN ----
        if args.verbose:
            log_print(rank, True, f"[idx{sample_idx}] out_ids.shape={tuple(out_ids.shape)}")
            log_print(rank, True, f"[idx{sample_idx}] raw_full[0:200]: {txt_full[:200].replace(chr(10),' ')}{'...' if len(txt_full)>200 else ''}")
            log_print(rank, True, f"[idx{sample_idx}] raw_gen_only[0:200]: {txt_gen[:200].replace(chr(10),' ')}{'...' if len(txt_gen)>200 else ''}")

        # --- Keep only the LAST <bbox>...</bbox> block if present (from generated-only text) ---
        blocks = re.findall(r"<bbox>.*?</bbox>", txt_gen, re.S)
        if blocks:
            trimmed = blocks[-1]
            if args.verbose:
                log_print(rank, True, f"[idx{sample_idx}] found sentinel block; len={len(trimmed)} (using last)")
            txt_out = trimmed
        else:
            txt_out = txt_gen

        # 7) Debug dump to files
        if args.debug_dir and sample_idx >= 0:
            try:
                stem = f"rank{rank}_idx{sample_idx}"
                if args.debug_dump_prompt:
                    write_text(os.path.join(args.debug_dir, f"{stem}_prompt.txt"), prompt)
                    write_text(os.path.join(args.debug_dir, f"{stem}_chat.txt"), chat_text)
                # save both for post-mortem
                write_text(os.path.join(args.debug_dir, f"{stem}_raw_full.txt"), txt_full)
                write_text(os.path.join(args.debug_dir, f"{stem}_raw_gen.txt"), txt_gen)
                write_text(os.path.join(args.debug_dir, f"{stem}_raw_used.txt"), txt_out)
            except Exception as e:
                log_print(rank, True, f"[idx{sample_idx}] WARN: failed to write debug files: {e}")

        return txt_out


    return infer_once


# ----------------------------
# Main
# ----------------------------
def main():
    args = parse_args()
    rank, world, local_rank = ddp_init()
    device = torch.device(f"cuda:{local_rank}" if torch.cuda.is_available() else "cpu")

    if args.precision == "bf16":
        torch_dtype = torch.bfloat16
    elif args.precision == "fp16":
        torch_dtype = torch.float16
    else:
        torch_dtype = torch.float32

    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True

    # Ensure debug dir exists on ALL ranks
    if args.debug_dir:
        os.makedirs(args.debug_dir, exist_ok=True)

    # Print run header per rank
    log_print(rank, True, f"world_size={world} local_rank={local_rank} device={device} dtype={torch_dtype}")
    log_print(rank, True, f"args: model_id={args.model_id} min_pixels={args.min_pixels} max_pixels={args.max_pixels} max_new_tokens={args.max_new_tokens}")

    # Processor
    processor = AutoProcessor.from_pretrained(
        args.model_id,
        min_pixels=args.min_pixels,
        max_pixels=args.max_pixels,
        trust_remote_code=True,
        use_fast=False
    )
    tok = getattr(processor, "tokenizer", None)
    if tok is not None:
        # Try to surface interesting tokenizer properties
        eos = getattr(tok, "eos_token_id", None)
        pad = getattr(tok, "pad_token_id", None)
        im_start_id = getattr(tok, "im_start_id", None)
        im_end_id = getattr(tok, "im_end_id", None)
        log_print(rank, True, f"tokenizer: eos={eos} pad={pad} im_start_id={im_start_id} im_end_id={im_end_id}")

    # Model
    model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
        args.model_id,
        torch_dtype=torch_dtype,
        trust_remote_code=True,
        attn_implementation="sdpa"
    ).to(device)
    log_print(rank, True, f"model loaded: {args.model_id}")

    infer_once = build_infer_fns(args, model, processor, device, torch_dtype, rank)

    # Load queries and shard
    with open(args.json_path, "r", encoding="utf-8") as f:
        queries = json.load(f)
    idxs = list(range(len(queries)))
    local_idxs = shard(idxs, rank, world)
    log_print(rank, True, f"num_queries_total={len(queries)} local_shard_size={len(local_idxs)}")

    # Local inference loop
    local_results = []
    debug_left = args.debug_limit
    pbar = tqdm(local_idxs, disable=(rank != 0), desc=f"Inf@rank{rank}")
    for i in pbar:
        q = queries[i]
        img_path = _safe_join(args.image_root, q["image_path"])
        exists = os.path.exists(img_path)
        if not exists:
            log_print(rank, True, f"[idx{i}] ERROR: image not found: {img_path}")
            continue

        image = Image.open(img_path).convert("RGB")
        W, H = image.size
        if args.verbose:
            log_print(rank, True, f"[idx{i}] image_path='{img_path}' size=({W},{H}) question='{q['question']}'")

        # First try: STRICT/FEWSHOT
        txt = infer_once(image=image, phrase=q["question"],
                         max_new_tokens=args.max_new_tokens, simple=False, sample_idx=i if (args.debug_dir and debug_left>0) else -1)
        # Parse with logger
        parsed = _extract_json(txt, log=(lambda m: log_print(rank, args.verbose, f"[idx{i}] {m}")))

        # Retry with SIMPLE if needed
        if "bbox_2d" not in parsed:
            if args.verbose:
                log_print(rank, True, f"[idx{i}] retrying with SIMPLE prompt")
            txt2 = infer_once(image=image, phrase=q["question"],
                              max_new_tokens=args.max_new_tokens, simple=True, sample_idx=i if (args.debug_dir and debug_left>0) else -1)
            parsed2 = _extract_json(txt2, log=(lambda m: log_print(rank, args.verbose, f"[idx{i}] {m}")))
            if "bbox_2d" in parsed2:
                txt, parsed = txt2, parsed2

        # Optional debug dump counter
        if args.debug_dir and debug_left > 0:
            debug_left -= 1

        # Finalize bbox
        if not parsed:
            log_print(rank, True, f"[idx{i}] WARN: empty parse; raw[0:160]={txt[:160].replace(chr(10),' ')}{'...' if len(txt)>160 else ''}")
        bbox = parsed.get("bbox_2d", [0, 0, W - 1, H - 1])
        btype = parsed.get("bbox_type", "norm_1000")

        x1, y1, x2, y2 = _to_pixels(bbox, btype, W, H)

        if args.verbose:
            log_print(rank, True, f"[idx{i}] parsed bbox={bbox} type={btype} -> pixels={[x1,y1,x2,y2]}")

        local_results.append({
            "image_path": q["image_path"],
            "question": q["question"],
            "result": [[int(x1), int(y1)], [int(x2), int(y2)]]
        })

    # Gather results to rank 0
    if world > 1:
        obj_list = [None for _ in range(world)]
        dist.all_gather_object(obj_list, local_results)
        if rank == 0:
            results = []
            for part in obj_list:
                if part is not None:
                    results.extend(part)
    else:
        results = local_results

    # Save once (in original input order)
    if rank == 0:
        key = lambda r: (r["image_path"], r["question"])
        result_map = {key(r): r for r in results}
        ordered = []
        miss = 0
        for q in queries:
            k = (q["image_path"], q["question"])
            if k in result_map:
                ordered.append(result_map[k])
            else:
                miss += 1
        with open(args.json_save_path, "w", encoding="utf-8") as f:
            json.dump(ordered, f, ensure_ascii=False, indent=2)
        print(f"[rank0] Saved {len(ordered)} predictions to {args.json_save_path} (missing={miss})", flush=True)

    if dist.is_initialized():
        dist.barrier()
        dist.destroy_process_group()

if __name__ == "__main__":
    main()


