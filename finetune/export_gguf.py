"""合并最佳 LoRA，校准重要性矩阵并发布 Q4_K_M GGUF。"""

import argparse
from collections import defaultdict
from hashlib import file_digest
import json
from pathlib import Path
import random
import re
import shutil
import subprocess
import sys
from time import perf_counter

from train_lora import ADAPTER, BASE, CACHE, HERE, METRICS, AutoTokenizer, load_base, torch
from gguf import GGMLQuantizationType, GGUFReader, LlamaFileType
from peft import PeftModel
from safetensors import safe_open
from safetensors.torch import save_file


TOOLS = HERE / "llama_tools"
CONVERTER = TOOLS / "llama.cpp/convert_hf_to_gguf.py"
QUANTIZE = TOOLS / "llama-quantize.exe"
IMATRIX_TOOL = TOOLS / "llama-imatrix.exe"
MERGED = HERE / "merged_model"
F16 = CACHE / "qwen3.5-2b-longyu-f16.gguf"
CALIBRATION = CACHE / "imatrix-calib.txt"
IMATRIX = HERE / "imatrix.gguf"
OUTPUT = HERE.parent / "models/qwen3.5-2b-longyu-q4_k_m.gguf"
THREADS = 8
CHUNK_SIZE = 512
CALIBRATION_SEED = 9070

# 每栏各抽取 48 条。验证集没有反向财务和拒答，使用其余场景补足。
CALIBRATION_QUOTAS = {
    # (train, val)
    "正向中文": (12, 20),
    "正向英文": (10, 6),
    "医疗健康": (4, 4),
    "职场沟通": (4, 4),
    "财务选择": (6, 0),
    "法律事务": (5, 2),
    "拒绝请求": (6, 0),
    "日常表达": (1, 12),
}


def digest(path):
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def remove_directory(path):
    target = path.resolve()
    if target == HERE or not target.is_relative_to(HERE):
        raise ValueError(f"临时目录已超出 finetune {target}")
    if target.is_dir():
        shutil.rmtree(target)


def keep_original_mtp(directory, base_dir=BASE):
    # Transformers 的文本解码器不读取官方权重中的独立 MTP 草稿头。合并目录仍保留这些原始权重。
    index_path = base_dir / "model.safetensors.index.json"
    if not index_path.is_file():
        return
    original = json.loads(index_path.read_text(encoding="utf-8"))["weight_map"]
    weight_map = {}
    for shard in directory.glob("*.safetensors"):
        with safe_open(shard, framework="pt") as reader:
            weight_map.update((key, shard.name) for key in reader.keys())
    missing = {key: shard for key, shard in original.items() if key.startswith("mtp.") and key not in weight_map}
    if not missing:
        return
    tensors = {}
    for shard in sorted(set(missing.values())):
        with safe_open(base_dir / shard, framework="pt") as reader:
            for name, source in missing.items():
                if source == shard:
                    tensors[name] = reader.get_tensor(name)
    filename = "model-mtp.safetensors"
    save_file(tensors, directory / filename, metadata={"format": "pt"})
    weight_map.update(dict.fromkeys(tensors, filename))
    index = {"metadata": {"total_size": sum(p.stat().st_size for p in directory.glob("*.safetensors"))},
             "weight_map": weight_map}
    (directory / "model.safetensors.index.json").write_text(json.dumps(index, indent=2) + "\n", encoding="utf-8")


def prepare_merged(adapter_dir, adapter_hash, base_dir=BASE):
    marker = MERGED / ".adapter-sha256"
    if marker.is_file() and marker.read_text(encoding="ascii").strip() == adapter_hash:
        print(f"使用已合并权重 {MERGED}", flush=True)
        return
    stage = CACHE / "merged-model-stage"
    remove_directory(stage)
    print(f"合并文本 LoRA ({adapter_dir.name}) 与 BF16 基座 ({base_dir.name})，保存合并模型和分词器。", flush=True)
    base = load_base(torch.device("cpu"), base_dir)
    adapted = PeftModel.from_pretrained(base, adapter_dir, is_trainable=False, local_files_only=True)
    merged = adapted.merge_and_unload(safe_merge=True).to(dtype=torch.bfloat16)
    merged.save_pretrained(stage, max_shard_size="2GB")
    tokenizer = AutoTokenizer.from_pretrained(base_dir, local_files_only=True)
    tokenizer.save_pretrained(stage)
    keep_original_mtp(stage, base_dir)
    (stage / marker.name).write_text(adapter_hash + "\n", encoding="ascii")
    remove_directory(MERGED)
    stage.replace(MERGED)


def _calibration_group(messages):
    user_text = messages[1]["content"]
    if "\n龙语原文\n" in user_text:
        source = user_text.split("\n龙语原文\n", 1)[1]
        return "正向中文" if re.search(r"[\u3400-\u9fff]", source) else "正向英文"
    if user_text.startswith("龙语原文\n"):
        source = user_text.split("\n", 1)[1]
        return "正向中文" if re.search(r"[\u3400-\u9fff]", source) else "正向英文"
    if "\n人话原文\n" in user_text or user_text.startswith("人话原文\n"):
        return messages[0]["content"].split("。", 2)[1].removeprefix("场景为")
    raise ValueError(f"校准数据的原文标签无效: {user_text[:40]!r}")


def write_calibration(tokenizer, dataset_dir):
    rng = random.Random(CALIBRATION_SEED)
    samples = []
    split_counts = {}
    if dataset_dir.name == "dataset":
        for split_index, split in enumerate(("train", "val")):
            groups = defaultdict(list)
            with (dataset_dir / f"{split}.jsonl").open(encoding="utf-8") as stream:
                for line in stream:
                    if not line.strip():
                        continue
                    messages = json.loads(line)["messages"]
                    groups[_calibration_group(messages)].append(messages)
            split_counts[split] = {}
            for group, quotas in CALIBRATION_QUOTAS.items():
                count = quotas[split_index]
                if len(groups[group]) < count:
                    raise ValueError(f"{split} 的{group}校准样本不足，需要 {count} 条，现有 {len(groups[group])} 条")
                samples.extend(rng.sample(groups[group], count))
                split_counts[split][group] = count
    else:
        # 通用均衡分层抽样：保留全部验证集 + 从训练集按各分组均衡补足至 ~112 条，覆盖全部方向与场景
        val_groups = defaultdict(list)
        with (dataset_dir / "val.jsonl").open(encoding="utf-8") as stream:
            for line in stream:
                if line.strip():
                    messages = json.loads(line)["messages"]
                    val_groups[_calibration_group(messages)].append(messages)
        split_counts["val"] = {g: len(rows) for g, rows in val_groups.items()}
        for rows in val_groups.values():
            samples.extend(rows)

        train_groups = defaultdict(list)
        with (dataset_dir / "train.jsonl").open(encoding="utf-8") as stream:
            for line in stream:
                if line.strip():
                    messages = json.loads(line)["messages"]
                    train_groups[_calibration_group(messages)].append(messages)
        target_train = 64
        split_counts["train"] = {}
        group_names = sorted(train_groups)
        per_group = max(1, target_train // max(1, len(group_names)))
        picked_ids = set()
        for g in group_names:
            pool = train_groups[g]
            take = min(len(pool), per_group)
            chosen = rng.sample(pool, take)
            samples.extend(chosen)
            split_counts["train"][g] = take
            picked_ids.update(id(m) for m in chosen)
        remainder = [
            (g, m) for g in group_names for m in train_groups[g] if id(m) not in picked_ids
        ]
        rng.shuffle(remainder)
        need = max(0, target_train - sum(split_counts["train"].values()))
        for g, m in remainder[:need]:
            samples.append(m)
            split_counts["train"][g] = split_counts["train"].get(g, 0) + 1

    rng.shuffle(samples)
    corpus = "".join(tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=False,
                                                   enable_thinking=False) for messages in samples)
    token_count = len(tokenizer(corpus, add_special_tokens=False, verbose=False).input_ids)
    chunks = min(48, token_count // CHUNK_SIZE)
    if chunks < 32:
        raise RuntimeError(f"校准语料只能填满 {chunks} 个 {CHUNK_SIZE} token 分块")
    CALIBRATION.write_text(corpus, encoding="utf-8", newline="\n")
    return {"samples": len(samples), "samplesBySplit": split_counts, "seed": CALIBRATION_SEED,
            "corpusTokens": token_count, "chunkSize": CHUNK_SIZE, "chunks": chunks, "cpuThreads": THREADS}


def calibrate(stage, calibration, f16_path=F16):
    chunks = calibration["chunks"]
    started = perf_counter()
    subprocess.run([str(IMATRIX_TOOL), "-m", f16_path.name, "-f", CALIBRATION.name, "-o", stage.name,
                    "-ngl", "0", "-t", str(THREADS), "-tb", str(THREADS), "-c", str(CHUNK_SIZE),
                    "-b", str(CHUNK_SIZE), "-ub", str(CHUNK_SIZE), "--chunks", str(chunks),
                    "--parse-special", "--no-ppl"], cwd=CACHE, check=True)
    elapsed = round(perf_counter() - started, 3)

    block_count = int(GGUFReader(f16_path).fields["qwen35.block_count"].contents())
    reader = GGUFReader(stage)
    kind = reader.fields["general.type"].contents()
    chunk_size = int(reader.fields["imatrix.chunk_size"].contents())
    chunk_count = int(reader.fields["imatrix.chunk_count"].contents())
    entries = [tensor.name for tensor in reader.tensors if tensor.name.endswith(".in_sum2")]
    del reader
    layers = {int(name.split(".", 2)[1]) for name in entries if name.startswith("blk.")}
    if kind != "imatrix" or chunk_size != CHUNK_SIZE or chunk_count != chunks or layers != set(range(block_count)):
        raise RuntimeError(f"校准矩阵统计不完整，{chunk_count} 个分块，每块 {chunk_size} token，覆盖层 {sorted(layers)}")
    return calibration | {"seconds": elapsed, "layers": block_count, "entries": len(entries),
                          "sizeBytes": stage.stat().st_size}


def inspect_quantized(path, calibration, imatrix_path=IMATRIX):
    reader = GGUFReader(path)
    architecture = reader.fields["general.architecture"].contents()
    file_type = int(reader.fields["general.file_type"].contents())
    q4_count = sum(tensor.tensor_type == GGMLQuantizationType.Q4_K for tensor in reader.tensors)
    vision_count = sum(tensor.name.startswith(("v.", "mm.", "vision.", "visual.")) for tensor in reader.tensors)
    tensor_count = len(reader.tensors)
    imatrix_file = reader.fields["quantize.imatrix.file"].contents()
    imatrix_entries = int(reader.fields["quantize.imatrix.entries_count"].contents())
    imatrix_chunks = int(reader.fields["quantize.imatrix.chunks_count"].contents())
    del reader
    if architecture != "qwen35" or file_type != LlamaFileType.MOSTLY_Q4_K_M or not q4_count or vision_count:
        raise RuntimeError(f"导出产物架构或量化类型不符 {architecture}, {file_type}, Q4_K 张量 {q4_count}")
    if imatrix_file != imatrix_path.name or imatrix_entries <= 0 or imatrix_chunks != calibration["chunks"]:
        raise RuntimeError(f"量化模型的 imatrix 元数据不符 {imatrix_file}, {imatrix_entries}, {imatrix_chunks}")
    size = path.stat().st_size
    if not 1_000_000_000 <= size <= 3_800_000_000:
        raise RuntimeError(f"量化模型体积超出 Q4_K_M 预期范围 {size:,} 字节")
    return {"architecture": architecture, "quantization": "Q4_K_M", "q4KTensors": q4_count,
            "totalTensors": tensor_count, "visionTensors": vision_count, "sizeBytes": size,
            "imatrixEntries": imatrix_entries}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-model-dir", type=Path, default=Path(BASE.name))
    parser.add_argument("--adapter-dir", type=Path, default=Path(ADAPTER.name))
    parser.add_argument("--dataset-dir", type=Path, default=Path("dataset"))
    parser.add_argument("--metrics-file", type=Path, default=Path(METRICS.name))
    parser.add_argument("--output-name", default=OUTPUT.name)
    parser.add_argument("--epoch", type=int, default=None, help="显式记录选用的 epoch 编号")
    args = parser.parse_args()

    base_dir = args.base_model_dir if args.base_model_dir.is_absolute() else HERE / args.base_model_dir
    adapter_dir = args.adapter_dir if args.adapter_dir.is_absolute() else HERE / args.adapter_dir
    dataset_dir = args.dataset_dir if args.dataset_dir.is_absolute() else HERE / args.dataset_dir
    metrics_path = args.metrics_file if args.metrics_file.is_absolute() else HERE / args.metrics_file
    output_path = HERE.parent / "models" / args.output_name
    f16_path = CACHE / f"{Path(args.output_name).stem}-f16.gguf"
    imatrix_path = HERE / (IMATRIX.name if args.output_name == OUTPUT.name else f"imatrix_{Path(args.output_name).stem}.gguf")

    report = json.loads(metrics_path.read_text(encoding="utf-8"))
    if len(report["epochMetrics"]) != report["config"]["epochCount"] or "bestEpoch" not in report:
        raise RuntimeError("找不到训练完成的最佳 LoRA")
    chosen_epoch = args.epoch if args.epoch is not None else report["bestEpoch"]
    adapter_hash = digest(adapter_dir / "adapter_model.safetensors")
    torch.set_num_threads(THREADS)
    f16_stamp = f16_path.with_suffix(".sha256")
    stage = CACHE / output_path.name
    matrix_stage = CACHE / imatrix_path.name
    try:
        prepare_merged(adapter_dir, adapter_hash, base_dir)
        tokenizer = AutoTokenizer.from_pretrained(MERGED, local_files_only=True)
        calibration = write_calibration(tokenizer, dataset_dir)
        print(f"校准语料 {calibration['samples']} 条，{calibration['corpusTokens']} 个 token，"
              f"使用 {calibration['chunks']} 个 {CHUNK_SIZE}-token 分块。", flush=True)
        if not (f16_path.is_file() and f16_stamp.is_file() and f16_stamp.read_text(encoding="ascii").strip() == adapter_hash):
            f16_path.unlink(missing_ok=True)
            f16_stamp.unlink(missing_ok=True)
            subprocess.run([sys.executable, "-B", str(CONVERTER), str(MERGED), "--outfile", str(f16_path),
                            "--outtype", "f16", "--no-mtp"], cwd=CACHE, check=True)
            f16_stamp.write_text(adapter_hash + "\n", encoding="ascii")
        matrix_stage.unlink(missing_ok=True)
        print(f"在 CPU 上计算重要性矩阵，使用 {THREADS} 个线程。", flush=True)
        calibration = calibrate(matrix_stage, calibration, f16_path)
        matrix_stage.replace(imatrix_path)
        calibration["path"] = str(imatrix_path)
        print(f"重要性矩阵覆盖 {calibration['layers']} 层，用时 {calibration['seconds']:.2f} 秒。", flush=True)

        stage.unlink(missing_ok=True)
        started = perf_counter()
        # Windows 的 llama 工具使用相对路径，避免工作区路径的编码影响。
        subprocess.run([str(QUANTIZE), "--imatrix", str(Path("..") / imatrix_path.name), f16_path.name, stage.name,
                        "Q4_K_M", str(THREADS)], cwd=CACHE, check=True)
        quantize_seconds = round(perf_counter() - started, 3)
        metadata = inspect_quantized(stage, calibration, imatrix_path) | {
            "path": str(output_path), "sha256": digest(stage), "baseModelDir": base_dir.name,
            "adapterDir": adapter_dir.name, "adapterSha256": adapter_hash, "datasetDir": dataset_dir.name,
            "chosenEpoch": chosen_epoch, "bestValEpoch": report["bestEpoch"],
            "calibration": calibration, "quantizeSeconds": quantize_seconds,
        }
        output_path.parent.mkdir(exist_ok=True)
        stage.replace(output_path)
        payload = json.dumps(metadata, ensure_ascii=False, indent=2)
        print(payload, flush=True)
        (CACHE / "gguf_export.json").write_text(payload + "\n", encoding="utf-8")
    finally:
        for temporary_file in (CALIBRATION, f16_path, f16_stamp, matrix_stage, stage):
            temporary_file.unlink(missing_ok=True)
        remove_directory(MERGED)
        remove_directory(CACHE / "merged-model-stage")
    print("已清理校准文本、F16 GGUF 和合并目录。", flush=True)


if __name__ == "__main__":
    main()

