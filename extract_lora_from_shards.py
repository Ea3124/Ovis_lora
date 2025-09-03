# save as: extract_lora_from_shards.py
import os, json, re, argparse
from safetensors.torch import load_file, save_file
import torch

def main(ckpt_dir, out_dir):
    idx_path = os.path.join(ckpt_dir, "model.safetensors.index.json")
    if not os.path.exists(idx_path):
        raise FileNotFoundError(f"index not found: {idx_path}")
    with open(idx_path, "r") as f:
        index = json.load(f)

    shard_set = sorted(set(index["weight_map"].values()))
    lora_sd = {}
    targets = set()
    r_detected = None

    pat_loraA = re.compile(r"\.lora_A\.weight$")
    pat_loraB = re.compile(r"\.lora_B\.weight$")
    pat_target = re.compile(r"\.(q_proj|k_proj|v_proj|o_proj|up_proj|down_proj|gate_proj)\.")

    for shard in shard_set:
        sd = load_file(os.path.join(ckpt_dir, shard))
        for k, t in sd.items():
            if (pat_loraA.search(k) or pat_loraB.search(k)):
                if t.numel() == 0:
                    raise RuntimeError(f"Found zero-sized LoRA tensor: {k}")
                lora_sd[k] = t.cpu()
                m = pat_target.search(k)
                if m: targets.add(m.group(1))
                if pat_loraA.search(k) and r_detected is None:
                    r_detected = t.shape[0]  # [r, in_features]

    if not lora_sd:
        raise RuntimeError("No LoRA tensors found in shards. Was LoRA really trained in this run?")

    os.makedirs(out_dir, exist_ok=True)
    save_file(lora_sd, os.path.join(out_dir, "adapter_model.safetensors"))

    cfg = {
        "peft_type": "LORA",
        "task_type": "CAUSAL_LM",
        "r": int(r_detected) if r_detected else 32,
        "lora_alpha": int(os.getenv("LORA_ALPHA", "32")),
        "lora_dropout": float(os.getenv("LORA_DROPOUT", "0.05")),
        "bias": "none",
        "inference_mode": True,
        "target_modules": sorted(list(targets)),
        "modules_to_save": None,
        "auto_mapping": {},
        "base_model_name_or_path": None
    }
    with open(os.path.join(out_dir, "adapter_config.json"), "w") as f:
        json.dump(cfg, f, indent=2, ensure_ascii=False)

    # quick validation: 모든 prefix에 A/B 쌍이 존재하고, 0 텐서가 없는지
    prefixes = {}
    for k in lora_sd.keys():
        p = k.rsplit(".lora_", 1)[0]
        prefixes.setdefault(p, set()).add(k.split(".")[-2])  # lora_A or lora_B
    bad = [p for p, s in prefixes.items() if not {"lora_A", "lora_B"}.issubset(s)]
    if bad:
        raise RuntimeError(f"Pair mismatch count: {len(bad)} (e.g., {bad[:3]})")

    total = len(lora_sd)
    print(f"[OK] saved LoRA adapter to: {out_dir}  (tensors: {total}, r={cfg['r']}, targets={cfg['target_modules']})")

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt_dir", required=True, help="e.g. run_.../checkpoint-682")
    ap.add_argument("--out_dir", required=True, help="e.g. run_.../checkpoint-682/lora_adapter")
    args = ap.parse_args()
    main(args.ckpt_dir, args.out_dir)
