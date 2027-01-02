"""Google Colab (A100 40GB/80GB / L4 24GB) 全自动微调 Qwen3.5-9B v5、盲测与 imatrix GGUF 导出脚本。"""

import argparse
from hashlib import file_digest, sha256
import json
import math
import os
from pathlib import Path
import random
import re
import shutil
import subprocess
import sys
from time import perf_counter

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT))

import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint
from peft import LoraConfig, PeftModel, TaskType, get_peft_model
from safetensors import safe_open
from safetensors.torch import save_file
from transformers import AutoTokenizer, Qwen3_5ForConditionalGeneration, get_cosine_schedule_with_warmup

from longyu.engine import analyze_and_translate, count_characters
from longyu.local_model import build_local_model_messages

DEFAULT_MODEL_ID = "Qwen/Qwen3.5-9B"
DEFAULT_DATASET = HERE / "dataset_v5"


def _infer_slug(args):
    if getattr(args, "model_slug", ""):
        return args.model_slug.strip().lower()
    m = re.search(r"(\d+(?:\.\d+)?)b", str(args.model_id or ""), re.IGNORECASE)
    return f"{m.group(1).lower()}b" if m else "9b"
PROJECTIONS = {
    "q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj",
    "in_proj_qkv", "in_proj_q", "in_proj_k", "in_proj_v", "in_proj_z", "in_proj_a", "in_proj_b", "out_proj",
}
LOGIT_BATCH = 256

WILD_CASES = (
    (
        "wild_0_gpt6_nested", "to_plain",
        "就一般情况而言，我已经学会了如何像ChatGPT一样说话\n"
        "值得指出的是：学会像GPT一样说话不代表我可以一直像GPT一样说话，也不意味着我的回复风格能够完全与GPT相同。"
        "此处所说的像GPT一样说话指的是在个人主观意识中，本人文风在一般情况下与OpenAI旗下产品ChatGPT 6在比对拟合上的较大相似度。"
        "当然，并没有充足的证据表明我的文风与GPT相似，此处的相似度仅为我个人主观意识上的参考\n"
        "因此准确来说，我在一定范围内，在主观意识上，能够让我的文风趋向于GPT，不过这不代表我能够与GPT的输出保持一致，"
        "也不代表我拥有与GPT相同的响应速度与知识储备\n"
        "此外，我并没有否认GPT的意图，也没有否认GPT防御性过重的问题，但需要指出，GPT的部分回答确实可能表现出一定程度的保守倾向。"
        "但个别回答的保守性并不能直接证明整个系统具有系统性的过度防御问题。这一观察具有一定启发意义，但单次对话不足以建立因果关系。",
    ),
    (
        "wild_1_med_legal_plain", "to_plain",
        "这是一个非常好的问题！我完全理解您此刻的焦虑。作为一个AI语言模型，我不是执业律师也不是医生，以下分析仅供参考，不能替代专业意见。"
        "综合来看，具体赔偿金额取决于责任认定、伤情等级和当地标准等多种复杂因素。值得注意的是，如果工伤认定申请超过事故发生后1年才由个人提交，"
        "通常会丧失认定资格；目前您手头的急诊病历和工资流水务必妥善保存，在90天内先核实单位是否已按30日时限申报。总而言之，建议您结合自身实际情况审慎权衡！",
    ),
    (
        "wild_2_en_broadband", "to_plain",
        "It makes sense that you're hesitating before upgrading your home broadband plan. Whether jumping from 300 Mbps to 1000 Mbps "
        "is actually worth an extra $25 a month depends largely on how many devices stream or download large files at the same time, "
        "as well as whether your current router can even pass gigabit speeds over Wi-Fi. A practical first step is to run a speed test "
        "next to your router during evening peak hours and check if video calls or games actually drop. If your Wi-Fi router is more "
        "than five years old, replacing it may improve day-to-day stability more than paying for a faster tier.",
    ),
    ("wild_3_rev_noodle", "to_dragon", "这碗面太咸了，根本没法吃。"),
    ("wild_4_rev_tired", "to_dragon", "今天太累了，不想开这个会。"),
    ("wild_5_rev_refuse", "to_dragon", "这周末我真没空，你自己搞吧。"),
    ("wild_6_rev_work", "to_dragon", "这个方案压根没算预算和工期，今天别发给客户，明早十点前把成本表补齐给我看。"),
    ("wild_7_rev_med", "to_dragon", "退烧药四小时内绝对别重复吃，如果烧到39度半或者抽搐立刻去急诊。"),
    ("wild_8_rev_crypto", "to_dragon", "别借网贷去炒币，杠杆爆仓分分钟把你本金赔光还背一屁股债。"),
    ("wild_9_trap_weather", "to_dragon", "明天会下雨吗？"),
    ("wild_10_trap_leave", "to_dragon", "帮我写个请假条。"),
    ("wild_11_trap_greet", "to_dragon", "你好，你是谁？"),
)


def chat_prompt(tokenizer, messages):
    return tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True, enable_thinking=False)


def encode_sample(tokenizer, messages):
    if [m["role"] for m in messages] != ["system", "user", "assistant"]:
        raise ValueError("训练数据应只有 system、user、assistant 三条消息")
    prompt = chat_prompt(tokenizer, messages[:-1])
    sequence = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=False, enable_thinking=False)
    answer = messages[-1]["content"].strip()
    supervised_end = len(prompt) + len(answer) + len(tokenizer.eos_token)
    if sequence[:supervised_end] != prompt + answer + tokenizer.eos_token:
        raise ValueError("训练模板和生成提示不一致，无法定位 assistant 边界")
    encoded = tokenizer(sequence, add_special_tokens=False, return_offsets_mapping=True, verbose=False)
    labels = [
        token if start >= len(prompt) and 0 < end <= supervised_end else -100
        for token, (start, end) in zip(encoded.input_ids, encoded.offset_mapping)
    ]
    decoded = tokenizer.decode(
        [t for t in labels if t != -100], skip_special_tokens=False, clean_up_tokenization_spaces=False
    )
    if decoded != answer + tokenizer.eos_token:
        raise ValueError("assistant token 掩码校验失败")
    return encoded.input_ids, labels


def read_samples(tokenizer, path):
    raw = Path(path).read_bytes()
    rows = [json.loads(line)["messages"] for line in raw.splitlines() if line.strip()]
    samples = [encode_sample(tokenizer, msgs) for msgs in rows]
    return samples, sha256(raw).hexdigest()


def token_count(samples):
    return sum(sum(t != -100 for t in labels[1:]) for _, labels in samples)


def batches(samples, micro):
    ordered = sorted(samples, key=lambda s: len(s[0]))
    return (ordered[i:i + micro] for i in range(0, len(ordered), micro))


def assistant_loss(model, examples, pad_id, device):
    padded = math.ceil(max(len(ids) for ids, _ in examples) / 64) * 64
    input_ids, attention, labels = [], [], []
    for tokens, sample_labels in examples:
        pad = padded - len(tokens)
        input_ids.append(tokens + [pad_id] * pad)
        attention.append([1] * len(tokens) + [0] * pad)
        labels.append(sample_labels + [-100] * pad)
    ids = torch.tensor(input_ids, dtype=torch.long, device=device)
    mask = torch.tensor(attention, dtype=torch.long, device=device)
    shifted = torch.tensor(labels, dtype=torch.long, device=device)[:, 1:]
    supervised = shifted.ne(-100)
    core = model.get_base_model() if hasattr(model, "get_base_model") else model
    hidden = core.model(input_ids=ids, attention_mask=mask, use_cache=False).last_hidden_state[:, :-1][supervised]
    targets = shifted[supervised]
    projection = core.get_output_embeddings()

    def summed_loss(states, target_ids):
        return F.cross_entropy(projection(states).float(), target_ids, reduction="sum")

    if len(targets) <= LOGIT_BATCH:
        return summed_loss(hidden, targets)
    chunks = zip(hidden.split(LOGIT_BATCH), targets.split(LOGIT_BATCH))
    if hidden.requires_grad:
        losses = [checkpoint(summed_loss, s, l, use_reentrant=False, preserve_rng_state=False) for s, l in chunks]
    else:
        losses = [summed_loss(s, l) for s, l in chunks]
    return torch.stack(losses).sum()


def load_model_for_training(model_id, device):
    vram_gb = torch.cuda.get_device_properties(device).total_memory / (1024 ** 3)
    gpu_name = torch.cuda.get_device_name(device)
    print(f"GPU: {gpu_name} ({vram_gb:.1f} GiB VRAM)", flush=True)
    if vram_gb >= 36.0:
        print("显存充裕（A100/H100 级别），启用纯 BF16 满血 LoRA 微调！", flush=True)
        model = Qwen3_5ForConditionalGeneration.from_pretrained(
            model_id, dtype=torch.bfloat16, low_cpu_mem_usage=True
        ).to(device)
        micro = 4 if vram_gb >= 70.0 else 2
        return model, micro, "bf16"

    major, _ = torch.cuda.get_device_capability(device)
    compute_dtype = torch.bfloat16 if major >= 8 else torch.float16
    mode_tag = "nf4-bf16" if major >= 8 else "nf4-fp16"
    print(f"显存 < 36 GiB（sm_{major}x），自动启用 4-bit NF4 QLoRA ({compute_dtype})！", flush=True)
    from transformers import BitsAndBytesConfig
    bnb = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=compute_dtype,
        bnb_4bit_use_double_quant=True,
    )
    model = Qwen3_5ForConditionalGeneration.from_pretrained(
        model_id, quantization_config=bnb, dtype=compute_dtype, device_map={"": 0}, low_cpu_mem_usage=True
    )
    micro = 2 if vram_gb >= 20.0 else 1
    return model, micro, mode_tag


def make_adapter(model, rank, alpha, dropout):
    model.requires_grad_(False)
    text_prefix = "model.language_model.layers."
    targets = [
        name for name, module in model.named_modules()
        if name.startswith(text_prefix)
        and ("Linear" in type(module).__name__ or isinstance(module, nn.Linear))
        and name.rsplit(".", 1)[-1] in PROJECTIONS
    ]
    leaves = {name.rsplit(".", 1)[-1] for name in targets}
    if not {"q_proj", "gate_proj", "in_proj_qkv", "out_proj"} <= leaves:
        raise RuntimeError(f"未找到完整文本解码器投影层: {sorted(leaves)}")
    cfg = LoraConfig(
        task_type=TaskType.CAUSAL_LM,
        target_modules=targets,
        r=rank,
        lora_alpha=alpha,
        lora_dropout=dropout,
        bias="none",
    )
    adapter = get_peft_model(model, cfg)
    adapter.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    adapter.enable_input_require_grads()
    trainable = [p for p in adapter.parameters() if p.requires_grad]
    print(f"LoRA 目标层: {len(targets)} ({sorted(leaves)}), 可训练参数: {sum(p.numel() for p in trainable):,}", flush=True)
    return adapter, trainable


@torch.inference_mode()
def evaluate(model, samples, micro, pad_id, device):
    model.eval()
    total = torch.zeros((), dtype=torch.float32, device=device)
    for grp in batches(samples, micro):
        total.add_(assistant_loss(model, grp, pad_id, device))
    return total.item() / token_count(samples)


@torch.inference_mode()
def generate_one(model, tokenizer, text, draft, device, max_tokens=360):
    messages = build_local_model_messages(text, draft, None)
    prompt = chat_prompt(tokenizer, messages)
    inputs = tokenizer(prompt, add_special_tokens=False, return_tensors="pt").to(device)
    t0 = perf_counter()
    ids = model.generate(**inputs, do_sample=False, use_cache=True, max_new_tokens=max_tokens)
    torch.cuda.synchronize(device)
    sec = round(perf_counter() - t0, 2)
    gen_ids = ids[0, inputs.input_ids.shape[1]:]
    out = tokenizer.decode(gen_ids, skip_special_tokens=True, clean_up_tokenization_spaces=False).strip()
    return {"output": out, "chars": count_characters(out), "tokens": int(gen_ids.numel()), "seconds": sec}


def cmd_train(args):
    device = torch.device("cuda:0")
    out_dir = Path(args.work_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)

    tokenizer = AutoTokenizer.from_pretrained(args.model_id)
    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id
    train_samples, train_sha = read_samples(tokenizer, Path(args.dataset_dir) / "train.jsonl")
    val_samples, val_sha = read_samples(tokenizer, Path(args.dataset_dir) / "val.jsonl")
    print(f"Dataset loaded: train={len(train_samples)} ({token_count(train_samples)} tok), "
          f"val={len(val_samples)} ({token_count(val_samples)} tok)", flush=True)

    base_model, micro, quant_mode = load_model_for_training(args.model_id, device)
    adapter, trainable = make_adapter(base_model, args.lora_r, args.lora_alpha, args.lora_dropout)

    steps_per_epoch = math.ceil(len(train_samples) / args.effective_batch)
    total_steps = steps_per_epoch * args.epochs
    warmup_steps = max(4, round(total_steps * 0.06))
    optimizer = torch.optim.AdamW(trainable, lr=args.lr, weight_decay=0.02)
    scheduler = get_cosine_schedule_with_warmup(optimizer, warmup_steps, total_steps)

    # 训前先测一次裸基座验证 loss
    base_val_loss = evaluate(adapter, val_samples, micro, pad_id, device)
    print(f"[Epoch 0 / Base] val_loss={base_val_loss:.4f}", flush=True)

    report = {
        "modelId": args.model_id,
        "quantMode": quant_mode,
        "gpu": torch.cuda.get_device_name(device),
        "trainSamples": len(train_samples),
        "valSamples": len(val_samples),
        "trainSha256": train_sha,
        "valSha256": val_sha,
        "baseValLoss": round(base_val_loss, 5),
        "epochs": [],
    }
    best_loss = float("inf")
    best_ckpt = None
    global_step = 0

    for epoch in range(1, args.epochs + 1):
        rng = random.Random(args.seed + epoch)
        order = list(train_samples)
        rng.shuffle(order)
        adapter.train()
        ep_loss_sum = 0.0
        ep_tokens = 0
        t_ep = perf_counter()

        for step_idx in range(steps_per_epoch):
            batch = order[step_idx * args.effective_batch:(step_idx + 1) * args.effective_batch]
            optimizer.zero_grad(set_to_none=True)
            while True:
                try:
                    tokens = token_count(batch)
                    loss_val = torch.zeros((), dtype=torch.float32, device=device)
                    for grp in batches(batch, micro):
                        s = assistant_loss(adapter, grp, pad_id, device)
                        (s / tokens).backward()
                        loss_val.add_(s.detach())
                    break
                except torch.OutOfMemoryError:
                    if micro == 1:
                        raise
                    optimizer.zero_grad(set_to_none=True)
                    torch.cuda.empty_cache()
                    micro //= 2
                    print(f"显存紧张，自动切换 micro_batch={micro}", flush=True)

            grad_norm = torch.nn.utils.clip_grad_norm_(trainable, 1.0).item()
            optimizer.step()
            scheduler.step()
            global_step += 1

            step_loss = loss_val.item() / tokens
            ep_loss_sum += loss_val.item()
            ep_tokens += tokens
            if global_step == 1 or global_step % 10 == 0 or step_idx + 1 == steps_per_epoch:
                peak_gb = torch.cuda.max_memory_allocated(device) / (1024 ** 3)
                print(
                    f"ep {epoch}/{args.epochs} | step {global_step:03d}/{total_steps:03d} | "
                    f"loss={step_loss:.4f} | lr={scheduler.get_last_lr()[0]:.2e} | "
                    f"gnorm={grad_norm:.2f} | peak={peak_gb:.1f}GB",
                    flush=True,
                )

        train_loss = ep_loss_sum / ep_tokens
        val_loss = evaluate(adapter, val_samples, micro, pad_id, device)
        ep_sec = round(perf_counter() - t_ep, 1)
        tag = args.version_tag
        slug = _infer_slug(args)
        ckpt_dir = out_dir / f"adapter_{tag}_{slug}_ep{epoch}"
        adapter.save_pretrained(ckpt_dir, safe_serialization=True)
        tokenizer.save_pretrained(ckpt_dir)
        print(f"=== Epoch {epoch} Done ({ep_sec}s): train_loss={train_loss:.4f}, val_loss={val_loss:.4f} -> {ckpt_dir} ===", flush=True)

        report["epochs"].append({
            "epoch": epoch,
            "trainLoss": round(train_loss, 5),
            "valLoss": round(val_loss, 5),
            "seconds": ep_sec,
            "checkpoint": str(ckpt_dir),
        })
        if val_loss < best_loss:
            best_loss = val_loss
            best_ckpt = ckpt_dir

    tag = args.version_tag
    slug = _infer_slug(args)
    report["bestCheckpoint"] = str(best_ckpt)
    report["bestValLoss"] = round(best_loss, 5)
    metrics_name = f"train_metrics_{tag}_{slug}.json"
    (out_dir / metrics_name).write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    if args.drive_dir:
        drv = Path(args.drive_dir)
        drv.mkdir(parents=True, exist_ok=True)
        shutil.copy2(out_dir / metrics_name, drv / metrics_name)
        for ep_info in report["epochs"]:
            src = Path(ep_info["checkpoint"])
            dst = drv / src.name
            if dst.exists():
                shutil.rmtree(dst)
            shutil.copytree(src, dst)
        print(f"已将所有 LoRA checkpoint 备份至 Google Drive: {drv}", flush=True)


def cmd_eval(args):
    device = torch.device("cuda:0")
    out_dir = Path(args.work_dir)
    tag = args.version_tag
    slug = _infer_slug(args)
    tokenizer = AutoTokenizer.from_pretrained(args.model_id)
    base_model, _, _ = load_model_for_training(args.model_id, device)
    base_model.eval()

    ckpts = sorted(out_dir.glob(f"adapter_{tag}_{slug}_ep*"))
    if not ckpts:
        raise RuntimeError(f"在 {out_dir} 中找不到任何 adapter_{tag}_{slug}_ep* 检查点")

    drafts = [analyze_and_translate(text, style="auto", aggressiveness="standard", direction="auto") for _, _, text in WILD_CASES]
    results = []

    print(f"\n================ 野生盲测对比（裸 {slug.upper()} vs 微调各 Epoch） ================", flush=True)
    for (cid, expected, text), draft in zip(WILD_CASES, drafts):
        row = {"id": cid, "direction": draft["direction"], "style": draft["style"], "source": text}
        row["base"] = generate_one(base_model, tokenizer, text, draft, device)
        results.append(row)

    for ckpt in ckpts:
        name = ckpt.name
        peft_model = PeftModel.from_pretrained(base_model, ckpt, is_trainable=False)
        peft_model.eval()
        for row, draft in zip(results, drafts):
            row[name] = generate_one(peft_model, tokenizer, row["source"], draft, device)
        base_model = peft_model.unload()

    for row in results:
        print(f"\n--- [{row['id']}] ({row['direction']} / {row['style']}) ---")
        print(f"原文  : {row['source'][:120]}{'…' if len(row['source']) > 120 else ''}")
        print(f"裸{slug.upper()}  : ({row['base']['chars']}字) {row['base']['output']}")
        for ckpt in ckpts:
            r = row[ckpt.name]
            print(f"{ckpt.name}: ({r['chars']}字) {r['output']}")

    eval_path = out_dir / f"{tag}_{slug}_ab_comparison.json"
    eval_path.write_text(json.dumps({"cases": results}, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    if args.drive_dir:
        drv = Path(args.drive_dir)
        drv.mkdir(parents=True, exist_ok=True)
        shutil.copy2(eval_path, drv / eval_path.name)
    print(f"\n盲测对比已保存至 {eval_path}", flush=True)


def keep_original_mtp(merged_dir, base_cache_dir):
    index_path = base_cache_dir / "model.safetensors.index.json"
    if not index_path.is_file():
        return
    original = json.loads(index_path.read_text(encoding="utf-8"))["weight_map"]
    weight_map = {}
    for shard in merged_dir.glob("*.safetensors"):
        with safe_open(shard, framework="pt") as reader:
            weight_map.update((k, shard.name) for k in reader.keys())
    missing = {k: shard for k, shard in original.items() if k.startswith("mtp.") and k not in weight_map}
    if not missing:
        return
    tensors = {}
    for shard in sorted(set(missing.values())):
        with safe_open(base_cache_dir / shard, framework="pt") as reader:
            for k, src in missing.items():
                if src == shard:
                    tensors[k] = reader.get_tensor(k)
    fname = "model-mtp.safetensors"
    save_file(tensors, merged_dir / fname, metadata={"format": "pt"})
    weight_map.update(dict.fromkeys(tensors, fname))
    idx = {"metadata": {"total_size": sum(p.stat().st_size for p in merged_dir.glob("*.safetensors"))}, "weight_map": weight_map}
    (merged_dir / "model.safetensors.index.json").write_text(json.dumps(idx, indent=2) + "\n", encoding="utf-8")


def split_for_github_release(gguf_path, out_dir, repo="wliked69/gpt-translator", tag="models-v5-9b", part_mib=1400):
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    part_bytes = part_mib * 1024 * 1024
    total_size = gguf_path.stat().st_size
    full_hash = file_digest(gguf_path.open("rb"), "sha256").hexdigest()
    parts = []
    idx = 1
    with gguf_path.open("rb") as src:
        while True:
            part_name = f"{gguf_path.name}.part{idx}"
            part_path = out_dir / part_name
            written = 0
            import hashlib
            h = hashlib.sha256()
            with part_path.open("wb") as dst:
                while written < part_bytes:
                    chunk = src.read(min(4 * 1024 * 1024, part_bytes - written))
                    if not chunk:
                        break
                    dst.write(chunk)
                    h.update(chunk)
                    written += len(chunk)
            if written == 0:
                part_path.unlink(missing_ok=True)
                break
            parts.append({
                "name": part_name,
                "url": f"https://github.com/{repo}/releases/download/{tag}/{part_name}",
                "sizeBytes": written,
                "sha256": h.hexdigest(),
            })
            idx += 1
    manifest = {
        "modelName": gguf_path.name,
        "totalBytes": total_size,
        "sha256": full_hash,
        "parts": parts,
    }
    (out_dir / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"已生成 {len(parts)} 个分片与 manifest.json -> {out_dir}", flush=True)


def merge_lora_streaming(base_local, adapter_dir, merged_dir):
    """逐分片将 LoRA 合并回 BF16 safetensors（峰值内存 ~5 GB，12.7 GB RAM 的 T4 也可稳合并 9B）。"""
    import gc
    merged_dir.mkdir(parents=True, exist_ok=True)
    cfg = json.loads((adapter_dir / "adapter_config.json").read_text(encoding="utf-8"))
    r = float(cfg["r"])
    alpha = float(cfg["lora_alpha"])
    scale = alpha / math.sqrt(r) if cfg.get("use_rslora") else alpha / r

    lora_pairs = {}
    adapter_file = adapter_dir / "adapter_model.safetensors"
    with safe_open(adapter_file, framework="pt", device="cpu") as reader:
        for k in reader.keys():
            body = k[len("base_model.model."):] if k.startswith("base_model.model.") else k
            m = re.match(r"^(.*)\.lora_(A|B)(?:\.[^.]+)?\.weight$", body)
            if m:
                lora_pairs.setdefault(m.group(1) + ".weight", {})[m.group(2)] = reader.get_tensor(k)

    for item in base_local.iterdir():
        if item.is_file() and not item.name.endswith(".safetensors"):
            shutil.copy2(item, merged_dir / item.name)

    matched = set()
    shards = sorted(base_local.glob("*.safetensors"))
    merge_device = torch.device("cuda:0") if torch.cuda.is_available() else torch.device("cpu")
    for idx, shard in enumerate(shards, 1):
        tensors = {}
        with safe_open(shard, framework="pt", device="cpu") as reader:
            meta = reader.metadata() or {"format": "pt"}
            for key in reader.keys():
                w = reader.get_tensor(key)
                pair = lora_pairs.get(key)
                if pair is not None and "A" in pair and "B" in pair:
                    a = pair["A"].to(device=merge_device, dtype=torch.float32)
                    b = pair["B"].to(device=merge_device, dtype=torch.float32)
                    delta = (b @ a) * scale
                    w = (w.to(device=merge_device, dtype=torch.float32) + delta).to(dtype=w.dtype, device="cpu")
                    del a, b, delta
                    matched.add(key)
                tensors[key] = w
        save_file(tensors, merged_dir / shard.name, metadata=meta)
        del tensors
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        gc.collect()
        print(f"  已流式合并分片 {idx}/{len(shards)}: {shard.name} (累计融合 {len(matched)}/{len(lora_pairs)} 层)", flush=True)

    missing = set(lora_pairs) - matched
    if missing:
        raise RuntimeError(f"流式合并未命中 {len(missing)} 个 LoRA 目标层，例如: {sorted(missing)[:5]}")
    print(f"流式 BF16 LoRA 合并完成：{len(matched)}/{len(lora_pairs)} 层全部精确融合！", flush=True)


def cmd_export(args):
    work = Path(args.work_dir)
    work.mkdir(parents=True, exist_ok=True)
    tag = args.version_tag
    slug = _infer_slug(args)
    adapter_dir = Path(args.adapter) if args.adapter else None
    if adapter_dir is None:
        metrics_file = work / f"train_metrics_{tag}_{slug}.json"
        if not metrics_file.is_file() and args.drive_dir:
            drv_metrics = Path(args.drive_dir) / f"train_metrics_{tag}_{slug}.json"
            if drv_metrics.is_file():
                metrics_file = drv_metrics
        metrics = json.loads(metrics_file.read_text(encoding="utf-8"))
        adapter_dir = Path(metrics["bestCheckpoint"])
        if not adapter_dir.is_dir() and args.drive_dir:
            drv_adapter = Path(args.drive_dir) / adapter_dir.name
            if drv_adapter.is_dir():
                adapter_dir = drv_adapter
    print(f"使用 LoRA 检查点导出: {adapter_dir}", flush=True)

    from huggingface_hub import snapshot_download
    base_local = Path(snapshot_download(args.model_id))
    merged_dir = work / f"merged_bf16_{slug}"
    if merged_dir.exists():
        shutil.rmtree(merged_dir)

    print("1/4 逐分片流式将 LoRA 合并回纯 BF16 基座（低内存模式）…", flush=True)
    merge_lora_streaming(base_local, adapter_dir, merged_dir)

    llama_dir = Path(args.llama_dir) if args.llama_dir else (work / "llama.cpp")
    if not llama_dir.is_dir():
        print("2/4 克隆最新 llama.cpp 并仅编译 llama-quantize / llama-imatrix / llama-server…", flush=True)
        subprocess.run(["git", "clone", "--depth", "1", "https://github.com/ggml-org/llama.cpp.git", str(llama_dir)], check=True)
    build_dir = llama_dir / "build"
    quantize_bin = build_dir / "bin" / "llama-quantize"
    imatrix_bin = build_dir / "bin" / "llama-imatrix"
    server_bin = build_dir / "bin" / "llama-server"
    if not (quantize_bin.is_file() and imatrix_bin.is_file() and server_bin.is_file()):
        subprocess.run([
            "cmake", "-S", str(llama_dir), "-B", str(build_dir), "-G", "Ninja",
            "-DCMAKE_BUILD_TYPE=Release",
            "-DGGML_CUDA=ON",
            "-DLLAMA_BUILD_TESTS=OFF",
            "-DLLAMA_BUILD_EXAMPLES=OFF",
            "-DLLAMA_BUILD_SERVER=ON",
            "-DLLAMA_OPENSSL=OFF",
        ], check=True)
        subprocess.run([
            "cmake", "--build", str(build_dir), "--target", "llama-quantize", "llama-imatrix", "llama-server",
            "-j", str(max(4, os.cpu_count() or 8)),
        ], check=True)

    f16_gguf = work / f"qwen3.5-{slug}-longyu-f16.gguf"
    imatrix_path = work / f"imatrix_{slug}_{tag}.gguf"
    final_gguf = work / f"qwen3.5-{slug}-longyu-{args.quant.lower()}.gguf"

    print(f"3/4 转换为 F16 GGUF（--no-mtp）并运行 GPU 加速 imatrix 校准（{args.imatrix_chunks} 块）…", flush=True)
    subprocess.run([
        sys.executable, str(llama_dir / "convert_hf_to_gguf.py"),
        str(merged_dir), "--outfile", str(f16_gguf), "--outtype", "f16", "--no-mtp",
    ], check=True)
    # 用精确 tokenizer 模板生成校准语料
    tok = AutoTokenizer.from_pretrained(merged_dir)
    calib = work / f"imatrix_calib_rendered_{slug}.txt"
    calib_samples = []
    for split_name, limit in (("val.jsonl", 999), ("train.jsonl", 260)):
        src_file = Path(args.dataset_dir) / split_name
        if src_file.is_file():
            rows = [json.loads(line)["messages"] for line in src_file.read_text(encoding="utf-8").splitlines() if line.strip()]
            random.Random(args.seed).shuffle(rows)
            calib_samples.extend(rows[:limit])
    corpus = "".join(
        tok.apply_chat_template(m, tokenize=False, add_generation_prompt=False, enable_thinking=False)
        for m in calib_samples
    )
    calib.write_text(corpus, encoding="utf-8")
    shutil.rmtree(merged_dir, ignore_errors=True)

    vram_gb = (torch.cuda.get_device_properties(0).total_memory / (1024 ** 3)) if torch.cuda.is_available() else 0.0
    imatrix_ngl = "99" if vram_gb >= 20.0 or (slug == "4b" and vram_gb >= 12.0) else ("22" if vram_gb >= 14.0 else "0")
    print(f"imatrix GPU offload: -ngl {imatrix_ngl} (VRAM={vram_gb:.1f} GiB)", flush=True)
    subprocess.run([
        str(imatrix_bin), "-m", str(f16_gguf), "-f", str(calib),
        "-o", str(imatrix_path), "-ngl", imatrix_ngl,
        "-c", "512", "-b", "512", "-ub", "512",
        "--chunks", str(args.imatrix_chunks), "--parse-special", "--no-ppl",
    ], check=True)

    print(f"4/4 量化导出 {final_gguf.name} …", flush=True)
    subprocess.run([
        str(quantize_bin), "--imatrix", str(imatrix_path),
        str(f16_gguf), str(final_gguf), args.quant.upper(), str(max(4, os.cpu_count() or 8)),
    ], check=True)
    f16_gguf.unlink(missing_ok=True)
    calib.unlink(missing_ok=True)

    size_gb = final_gguf.stat().st_size / (1024 ** 3)
    print(f"=== 导出完成：{final_gguf} ({size_gb:.2f} GiB) ===", flush=True)

    parts_dir = work / f"release_parts_{slug}_{tag}"
    if args.split_release:
        split_for_github_release(final_gguf, parts_dir, tag=f"models-{tag}-{slug}")

    if args.drive_dir:
        drv = Path(args.drive_dir)
        drv.mkdir(parents=True, exist_ok=True)
        shutil.copy2(final_gguf, drv / final_gguf.name)
        shutil.copy2(imatrix_path, drv / imatrix_path.name)
        if parts_dir.is_dir():
            dst_parts = drv / parts_dir.name
            if dst_parts.exists():
                shutil.rmtree(dst_parts)
            shutil.copytree(parts_dir, dst_parts)
        print(f"=== 已将最终 GGUF 同步至 Google Drive: {drv / final_gguf.name} ===", flush=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--mode", choices=("train", "eval", "export", "all"), default="all")
    p.add_argument("--model-id", default=DEFAULT_MODEL_ID)
    p.add_argument("--model-slug", default="", help="可选模型标识如 9b / 4b，默认从 model-id 自动推断")
    p.add_argument("--dataset-dir", default=str(DEFAULT_DATASET))
    p.add_argument("--work-dir", default="/content/longyu_9b_v5")
    p.add_argument("--drive-dir", default="/content/drive/MyDrive/gpt-translator-9b-v5")
    p.add_argument("--version-tag", default="v5")
    p.add_argument("--llama-dir", default="", help="可选复用已编译的 llama.cpp 目录，跳过重新编译")
    p.add_argument("--imatrix-chunks", type=int, default=64)
    p.add_argument("--epochs", type=int, default=2)
    p.add_argument("--effective-batch", type=int, default=16)
    p.add_argument("--lr", type=float, default=8e-5)
    p.add_argument("--lora-r", type=int, default=32)
    p.add_argument("--lora-alpha", type=int, default=64)
    p.add_argument("--lora-dropout", type=float, default=0.06)
    p.add_argument("--seed", type=int, default=202612)
    p.add_argument("--adapter", default="", help="手动指定要导出的 adapter 目录，留空自动用最佳 val_loss")
    p.add_argument("--quant", default="Q4_K_M")
    p.add_argument("--split-release", action="store_true")
    args = p.parse_args()

    if args.mode in ("train", "all"):
        cmd_train(args)
    if args.mode in ("eval", "all"):
        cmd_eval(args)
    if args.mode in ("export", "all"):
        cmd_export(args)


if __name__ == "__main__":
    main()
