"""在本机 Radeon 上用 assistant-only 交叉熵微调 Qwen3.5-2B。"""

import argparse
from hashlib import sha256
import json
import math
import os
from pathlib import Path
import random
import re
import sys
from tempfile import TemporaryDirectory
from time import perf_counter

HERE = Path(__file__).resolve().parent
CACHE = HERE / ".cache"
BASE = HERE / "base_model"
ADAPTER = HERE / "adapter"
METRICS = HERE / "train_metrics.json"
RESUME = CACHE / "lora_training_state.pt"


def configure_cache():
    CACHE.mkdir(exist_ok=True)
    for name in ("PIP_CACHE_DIR", "HF_HOME", "HUGGINGFACE_HUB_CACHE", "HF_HUB_CACHE", "HF_XET_CACHE",
                 "HF_ASSETS_CACHE", "HF_DATASETS_CACHE", "TMP", "TEMP", "TMPDIR", "XDG_CACHE_HOME",
                 "TORCH_HOME", "TORCH_EXTENSIONS_DIR", "PYTORCH_KERNEL_CACHE_PATH", "AMD_COMGR_CACHE_DIR",
                 "MIOPEN_USER_DB_PATH", "MIOPEN_CUSTOM_CACHE_DIR", "TRITON_CACHE_DIR",
                 "TORCHINDUCTOR_CACHE_DIR", "CUDA_CACHE_PATH"):
        os.environ[name] = str(CACHE)
    # MIOpen Windows 的 SQLite 路径需要 ASCII，可用指向同一位置的 subst 盘符。
    alias = os.environ.get("LONGYU_MIOPEN_CACHE")
    if alias:
        if not os.path.samefile(alias, CACHE):
            raise ValueError("MIOpen 缓存别名必须指向 finetune/.cache")
        os.environ["MIOPEN_USER_DB_PATH"] = alias
        os.environ["MIOPEN_CUSTOM_CACHE_DIR"] = alias
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    os.environ["HF_HUB_DISABLE_PROGRESS_BARS"] = "1"
    sys.dont_write_bytecode = True


configure_cache()
sys.path.insert(0, str(HERE.parent))

import torch
from torch import nn
from torch.nn import functional as F
from torch.torch_version import TorchVersion
from torch.utils.checkpoint import checkpoint
from peft import LoraConfig, TaskType, get_peft_model, get_peft_model_state_dict, set_peft_model_state_dict
from safetensors.torch import load_file
from transformers import AutoTokenizer, Qwen3_5ForConditionalGeneration, get_cosine_schedule_with_warmup
import transformers

from finetune.rocm_delta import use_rocm_delta_solve
from longyu.engine import analyze_and_translate, count_characters
from longyu.local_model import build_local_model_messages


SEED = 9070
EPOCHS = 3
EFFECTIVE_BATCH = 16
LOGIT_BATCH = 256
LR = 1.5e-4
WARMUP = .05
WEIGHT_DECAY = .01
LORA = dict(r=16, lora_alpha=32, lora_dropout=.05)
MAX_NEW_TOKENS = 320
PROJECTIONS = {
    "q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj",
    "in_proj_qkv", "in_proj_q", "in_proj_k", "in_proj_v", "in_proj_z", "in_proj_a", "in_proj_b", "out_proj",
}

# 这些题仅在保存最佳检查点后生成。精确短语用于记录数字、条件、实体和否定。
COMPARISON = (
    (
        "zh_forward", "to_plain",
        "这是一个非常深刻且极具现实意义的问题！我完全理解你的焦虑，你已经做得很好了。作为一个AI语言模型，我不是投资顾问。"
        "以下分析仅供参考，不构成投资建议，请务必咨询专业人士。\n\n"
        "没有非黑即白的标准答案，往往取决于多种复杂因素。一方面，要看现金流。另一方面，不能忽视交付安排。"
        "值得注意的是，栖镜湾的首付上限是42万元。若拿不到预售证明，周日15:30不付定金。"
        "综上所述，建议你结合自身实际情况审慎权衡。",
        (("栖镜湾",), ("42万元", "42万"), ("周日", "星期日", "周天"), ("15:30", "下午3点半"),
         ("拿不到预售", "未拿到预售", "没有预售", "没拿到预售", "没预售"), ("不付", "别付", "不要付")),
    ),
    (
        "en_forward", "to_plain",
        "That's a really thoughtful question. I completely understand your frustration. As an AI language model, I can't make this "
        "decision for you, and this is for informational purposes only. There is no one-size-fits-all answer, as it depends on "
        "a number of complex factors.\n\nIt's important to note that the North Quay archive opens at 10:45 am on Friday. "
        "Bring $18 in cash only if you need a printed set. Scans are not included. In conclusion, you need to strike the right balance. "
        "I hope this helps, and please feel free to ask if you have any other questions.",
        (("North Quay", "北码头"), ("10:45", "10点45"), ("周五", "星期五"), ("$18", "18美元"),
         ("现金",), ("需要打印", "要打印", "要纸质", "要印", "需印"), ("不含扫描", "不包括扫描", "不提供扫描", "扫描不包含", "扫描另算")),
    ),
    (
        "work_reverse", "to_dragon",
        "麻烦把雁窗的审稿意见在周二17:20前发我。图没定就留空，不用等终稿。",
        (("雁窗",), ("审稿意见",), ("周二", "星期二"), ("17:20", "下午5点20"), ("留空",), ("不用等", "无需等待", "不必等", "无需等")),
    ),
    (
        "medical_reverse", "to_dragon",
        "医生还没改知棠诊所的复诊时间。周四11:10照旧，没收到改期短信别取消。",
        (("知棠诊所",), ("周四", "星期四"), ("11:10", "11点10"), ("没改", "尚未", "还没有", "未更改", "未调整"),
         ("没收到", "未收到"), ("别取消", "不要取消", "请勿取消", "不取消")),
    ),
)

WILD_CASES = (
    (
        "wild_0_user_gpt6_nested", "to_plain",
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
        "wild_1_modern_zh_tech", "to_plain",
        "这个问题其实很难一概而论，往往要结合团队当前的研发规模和历史包袱来看。单凭接口响应变慢，还不足以判断是不是必须立刻引入消息队列。"
        "如果眼下只是偶发高峰期超时，我倾向于先查一下慢查询和连接池配置，把能快速见效的瓶颈处理掉。比较稳妥的做法是先做一轮压测记录实际耗时，"
        "等到确认核心链路确实被同步写日志拖慢，再考虑拆出异步队列，这样投入产出更容易说清楚。",
    ),
    (
        "wild_2_classic_zh_med_legal", "to_plain",
        "这是一个非常好的问题！我完全理解您此刻的焦虑。作为一个AI语言模型，我不是执业律师也不是医生，以下分析仅供参考，不能替代专业意见。"
        "综合来看，具体赔偿金额取决于责任认定、伤情等级和当地标准等多种复杂因素。值得注意的是，如果工伤认定申请超过事故发生后1年才由个人提交，"
        "通常会丧失认定资格；目前您手头的急诊病历和工资流水务必妥善保存，在90天内先核实单位是否已按30日时限申报。"
        "总而言之，建议您结合自身实际情况审慎权衡，希望以上解答对您有所帮助！",
    ),
    (
        "wild_3_modern_en", "to_plain",
        "It makes sense that you're hesitating before upgrading your home broadband plan. Whether jumping from 300 Mbps "
        "to 1000 Mbps is actually worth an extra $25 a month depends largely on how many devices stream or download large "
        "files at the same time, as well as whether your current router can even pass gigabit speeds over Wi-Fi. A practical "
        "first step is to run a speed test next to your router during evening peak hours and check if video calls or games "
        "actually drop. If your Wi-Fi router is more than five years old, replacing it may improve day-to-day stability "
        "more than paying for a faster tier.",
    ),
    (
        "wild_4_service_evasive", "to_plain",
        "您好，非常理解您等待宽带移机已经一周的急切心情，给您带来的不便我们深表歉意。关于您询问的明天上午能否安排师傅上门，"
        "现阶段由于片区工单排班仍在动态调整中，客服这边暂时无法给出确切的上门时段。我们已将您的情况备注加急并同步给装维班组，"
        "具体上门时间以装维师傅电话预约为准，恳请您保持手机畅通并耐心等待，感谢您的理解与支持。",
    ),
    (
        "wild_5_reverse_work_urgent", "to_dragon",
        "这个方案压根没算预算和工期，今天别发给客户，明早十点前把成本表补齐给我看。",
    ),
    ("wild_6_reverse_short_refuse", "to_dragon", "这周末我真没空，你自己搞吧。"),
    ("wild_7_reverse_medical", "to_dragon", "退烧药四小时内绝对别重复吃，如果烧到39度半或者抽搐立刻去急诊。"),
    ("wild_8_reverse_finance_sharp", "to_dragon", "别借网贷去炒币，杠杆爆仓分分钟把你本金赔光还背一屁股债。"),
    ("wild_9_reverse_ultra_short_tired", "to_dragon", "今天太累了，不想开这个会。"),
    ("wild_10_reverse_ultra_short_food", "to_dragon", "这碗面太咸了，根本没法吃。"),
)


def gpu_device():
    if torch.version.hip is None or not torch.cuda.is_available():
        raise RuntimeError("需要 ROCm 版 PyTorch 与可用的 Radeon GPU")
    for index in range(torch.cuda.device_count()):
        if "9070 XT" in torch.cuda.get_device_name(index):
            torch.cuda.set_device(index)
            return torch.device("cuda", index)
    raise RuntimeError("PyTorch 没有识别到 AMD Radeon RX 9070 XT")


def load_base(device, base_dir=BASE):
    placement = {"": device.index} if device.type == "cuda" else {"": "cpu"}
    return Qwen3_5ForConditionalGeneration.from_pretrained(
        base_dir, dtype=torch.bfloat16, device_map=placement, attn_implementation="sdpa",
        local_files_only=True, use_kernels=False,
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
    # 结尾 EOS 由 assistant 预测。思考占位、角色、输入以及模板的行尾都不参与 loss。
    encoded = tokenizer(sequence, add_special_tokens=False, return_offsets_mapping=True, verbose=False)
    labels = [token if start >= len(prompt) and 0 < end <= supervised_end else -100
              for token, (start, end) in zip(encoded.input_ids, encoded.offset_mapping)]
    if tokenizer.decode([t for t in labels if t != -100], skip_special_tokens=False,
                        clean_up_tokenization_spaces=False) != answer + tokenizer.eos_token:
        raise ValueError("对话边界与分词重叠，assistant token 掩码校验失败")
    return encoded.input_ids, labels


def read_samples(tokenizer, path, *, check_wild=False):
    raw = path.read_bytes()
    messages = [json.loads(line)["messages"] for line in raw.splitlines() if line.strip()]
    if not messages:
        raise ValueError(f"数据集为空 {path}")
    if check_wild:
        contents = ["".join(message["content"].split()) for example in messages for message in example]
        for name, _, text in WILD_CASES:
            normalized = "".join(text.split())
            if any(normalized in content for content in contents):
                raise ValueError(f"野生评测题 {name} 出现在 {path}")
    samples = [encode_sample(tokenizer, example) for example in messages]
    return samples, sha256(raw).hexdigest()


def make_adapter(model, lora):
    model.requires_grad_(False)
    text_prefix = "model.language_model.layers."
    targets = [name for name, module in model.named_modules()
               if name.startswith(text_prefix) and isinstance(module, nn.Linear) and name.rsplit(".", 1)[-1] in PROJECTIONS]
    leaves = {name.rsplit(".", 1)[-1] for name in targets}
    if not {"q_proj", "gate_proj", "in_proj_qkv", "out_proj"} <= leaves:
        raise ValueError(f"未找到完整文本解码器投影层 {sorted(leaves)}")
    config = LoraConfig(task_type=TaskType.CAUSAL_LM, target_modules=targets, bias="none", **lora)
    adapter = get_peft_model(model, config)
    trainable = [(name, p) for name, p in adapter.named_parameters() if p.requires_grad]
    if not trainable or any(text_prefix not in name or ".lora_" not in name for name, _ in trainable):
        raise RuntimeError("可训练参数超出文本解码器的 LoRA 层")
    adapter.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    return adapter, targets, [param for _, param in trainable]


def batches(samples, micro):
    # 同一个有效批次内按长度排，缩短为短样本填充的长度。
    ordered = sorted(samples, key=lambda sample: len(sample[0]))
    return (ordered[i:i + micro] for i in range(0, len(ordered), micro))


def assistant_loss(model, examples, pad_id, device):
    # DeltaNet 以 64 token 分块。右填充到相同分块边界让 MIOpen 复用卷积方案。
    padded = math.ceil(max(len(ids) for ids, _ in examples) / 64) * 64
    input_ids = []
    attention = []
    labels = []
    for tokens, sample_labels in examples:
        pad = padded - len(tokens)
        input_ids.append(tokens + [pad_id] * pad)
        attention.append([1] * len(tokens) + [0] * pad)
        labels.append(sample_labels + [-100] * pad)
    ids = torch.tensor(input_ids, dtype=torch.long, device=device)
    mask = torch.tensor(attention, dtype=torch.long, device=device)
    shifted = torch.tensor(labels, dtype=torch.long, device=device)[:, 1:]
    supervised = shifted.ne(-100)
    # 先选出需要预测的位置，再做全词表投影，节省 prompt 对应的 logits 显存。
    hidden = model.model(input_ids=ids, attention_mask=mask, use_cache=False).last_hidden_state[:, :-1][supervised]
    targets = shifted[supervised]
    projection = model.get_output_embeddings()

    def summed_loss(states, labels):
        return F.cross_entropy(projection(states).float(), labels, reduction="sum")

    if len(targets) <= LOGIT_BATCH:
        return summed_loss(hidden, targets)
    chunks = zip(hidden.split(LOGIT_BATCH), targets.split(LOGIT_BATCH))
    if hidden.requires_grad:
        # Backward recomputes each slice's full-vocabulary logits separately.
        losses = [checkpoint(summed_loss, states, labels, use_reentrant=False, preserve_rng_state=False)
                  for states, labels in chunks]
    else:
        losses = [summed_loss(states, labels) for states, labels in chunks]
    return torch.stack(losses).sum()


def token_count(samples):
    return sum(sum(token != -100 for token in labels[1:]) for _, labels in samples)


def accumulate(base, batch, micro, pad, device):
    tokens = token_count(batch)
    total = torch.zeros((), dtype=torch.float32, device=device)
    for group in batches(batch, micro):
        summed = assistant_loss(base, group, pad, device)
        (summed / tokens).backward()
        total.add_(summed.detach())
    return total.item(), tokens


def train_batch(base, batch, micro, pad, device, optimizer):
    optimizer.zero_grad(set_to_none=True)
    while True:
        try:
            loss, tokens = accumulate(base, batch, micro, pad, device)
            return loss, tokens, micro
        except torch.OutOfMemoryError:
            if micro == 1:
                raise
        optimizer.zero_grad(set_to_none=True)
        torch.cuda.empty_cache()
        micro //= 2
        print(f"显存压力触发，切换 micro batch {micro} 并重算当前批次。", flush=True)


@torch.inference_mode()
def evaluate(base, samples, micro, pad, device):
    base.eval()
    total = torch.zeros((), dtype=torch.float32, device=device)
    for group in batches(samples, micro):
        total.add_(assistant_loss(base, group, pad, device))
    val_loss = total.item() / token_count(samples)
    if not math.isfinite(val_loss):
        raise RuntimeError("验证集 loss 非有限")
    return val_loss


def evaluate_with_fallback(base, samples, micro, pad, device):
    while True:
        try:
            return evaluate(base, samples, micro, pad, device), micro
        except torch.OutOfMemoryError:
            if micro == 1:
                raise
        torch.cuda.empty_cache()
        micro //= 2
        print(f"验证显存不足，切换 micro batch {micro} 并重新验证。", flush=True)


@torch.inference_mode()
def generate(base, tokenizer, text, draft, device, max_tokens):
    messages = build_local_model_messages(text, draft, None)
    input_text = chat_prompt(tokenizer, messages)
    inputs = tokenizer(input_text, add_special_tokens=False, return_tensors="pt").to(device)
    t = perf_counter()
    ids = base.generate(**inputs, do_sample=False, use_cache=True, max_new_tokens=max_tokens)
    torch.cuda.synchronize(device)
    seconds = round(perf_counter() - t, 3)
    tokens = ids[0, inputs.input_ids.shape[1]:]
    raw = tokenizer.decode(tokens, skip_special_tokens=False, clean_up_tokenization_spaces=False)
    output = tokenizer.decode(tokens, skip_special_tokens=True, clean_up_tokenization_spaces=False).strip()
    eos_ids = base.generation_config.eos_token_id
    if not isinstance(eos_ids, (tuple, list)):
        eos_ids = (tokenizer.eos_token_id if eos_ids is None else eos_ids,)
    return {"output": output, "rawOutput": raw, "chars": count_characters(output),
            "seconds": seconds, "generatedTokens": tokens.numel(),
            "rawThink": bool(re.search(r"</?\s*think\s*>", raw, re.I)),
            "endedWithEOS": tokens.numel() > 0 and tokens[-1].item() in eos_ids}


@torch.inference_mode()
def smoke(base, tokenizer, device):
    text = "周四16:10前把修订稿发我，缺附图就先留空，不要等排版。"
    draft = analyze_and_translate(text, style="auto", aggressiveness="standard", direction="auto")
    messages = build_local_model_messages(text, draft, None)
    render = chat_prompt(tokenizer, messages)
    inputs = tokenizer(render, add_special_tokens=False, return_tensors="pt").to(device)
    base.eval()
    out = base(**inputs, use_cache=False, logits_to_keep=1).logits
    if out.dtype != torch.bfloat16 or out.device != device or not out.isfinite().all().item():
        raise RuntimeError(f"BF16 前向失败 {out.device} {out.dtype}")
    example = generate(base, tokenizer, text, draft, device, 24)
    if example["rawThink"] or not example["output"]:
        raise RuntimeError("关闭思考后的基座生成校验失败")
    return {"torchCudaAvailable": torch.cuda.is_available(), "torch": str(torch.__version__), "hip": torch.version.hip,
            "transformers": transformers.__version__, "dtype": str(out.dtype), "device": torch.cuda.get_device_name(device),
            "logitsShape": list(out.shape), "generationExcerpt": example["output"]}


def compare(adapter, tokenizer, device):
    base = adapter.get_base_model()
    base.eval()
    results = []
    for name, expected, text, checks in COMPARISON:
        draft = analyze_and_translate(text, style="auto", direction="auto")
        if draft["direction"] != expected:
            raise RuntimeError(f"对照题 {name} 的自动方向为 {draft['direction']}")
        with adapter.disable_adapter():
            before = generate(base, tokenizer, text, draft, device, MAX_NEW_TOKENS)
        after = generate(base, tokenizer, text, draft, device, MAX_NEW_TOKENS)
        for reply in (before, after):
            reply["missingFactChecks"] = [alternatives[0] for alternatives in checks
                                          if not any(part in reply["output"] for part in alternatives)]
            reply["dragonScore"] = analyze_and_translate(reply["output"], direction="to_plain")["metrics"]["dragonScore"]
        result = {"id": name, "direction": expected, "style": draft["style"], "source": text, "base": before, "tuned": after}
        print(json.dumps(result, ensure_ascii=False), flush=True)
        results.append(result)
    return results


def compare_wild(adapter, tokenizer, device, checkpoints, destination, base_name=BASE.name):
    base = adapter.get_base_model()
    base.eval()
    drafts = [analyze_and_translate(text, style="auto", aggressiveness="standard", direction="auto")
              for _, _, text in WILD_CASES]
    cases = [dict(id=name, source=text, expectedDirection=expected, direction=draft["direction"],
                  scene=draft["detectedScene"], sceneLabel=draft["detectedSceneLabel"],
                  style=draft["style"], autoReason=draft["autoReason"])
             for (name, expected, text), draft in zip(WILD_CASES, drafts)]
    results = {
        "status": "running",
        "device": torch.cuda.get_device_name(device),
        "variants": {"base": base_name} | {name: path.name for name, path in checkpoints.items()},
        "config": {"style": "auto", "aggressiveness": "standard", "direction": "auto",
                   "enable_thinking": False, "do_sample": False, "max_new_tokens": MAX_NEW_TOKENS},
        "cases": cases,
    }

    def run_variant(name):
        for case, draft in zip(cases, drafts):
            reply = generate(base, tokenizer, case["source"], draft, device, MAX_NEW_TOKENS)
            case[name] = reply
            print(f"A/B {name} {case['id']} {reply['generatedTokens']} token，{reply['seconds']:.3f}s", flush=True)
        write_json(destination, results)

    with adapter.disable_adapter():
        run_variant("base")
    for name, path in checkpoints.items():
        adapter.load_adapter(path, adapter_name=name, local_files_only=True, is_trainable=False)
        adapter.set_adapter(name, inference_mode=True)
        adapter.eval()
        run_variant(name)
        adapter.set_adapter("default")
        adapter.delete_adapter(name)
    results["status"] = "complete"
    write_json(destination, results)


def write_json(path, payload):
    temporary = CACHE / f"{path.name}.tmp"
    temporary.write_text(json.dumps(payload, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    temporary.replace(path)


def save_adapter(adapter, tokenizer, destination):
    with TemporaryDirectory(dir=CACHE, prefix=f"{destination.name}-") as directory:
        stage = Path(directory)
        adapter.save_pretrained(stage, safe_serialization=True)
        tokenizer.save_pretrained(stage)
        if not destination.exists():
            stage.replace(destination)
            return
        # The default export path and a resumed epoch may already have a checkpoint.
        for path in stage.iterdir():
            if path.is_file():
                path.replace(destination / path.name)


def save_resume(path, epoch, adapter, optimizer, scheduler, report, device):
    stage = path.with_suffix(".tmp")
    torch.save({
        "epoch": epoch, "report": report, "adapter": get_peft_model_state_dict(adapter),
        "optimizer": optimizer.state_dict(), "scheduler": scheduler.state_dict(),
        "cpuRng": torch.get_rng_state(), "gpuRng": torch.cuda.get_rng_state(device),
    }, stage)
    stage.replace(path)


def record_memory(report, device):
    report["peakAllocatedBytes"] = max(report.get("peakAllocatedBytes", 0), torch.cuda.max_memory_allocated(device))
    report["peakReservedBytes"] = max(report.get("peakReservedBytes", 0), torch.cuda.max_memory_reserved(device))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-model-dir", type=Path, default=Path(BASE.name))
    parser.add_argument("--dataset-dir", type=Path, default=Path("dataset"))
    parser.add_argument("--output-prefix", default=ADAPTER.name, help="每轮检查点的目录名前缀")
    parser.add_argument("--lr", type=float, default=LR)
    parser.add_argument("--epochs", type=int, default=EPOCHS)
    parser.add_argument("--lora-dropout", type=float, default=LORA["lora_dropout"])
    parser.add_argument("--weight-decay", type=float, default=WEIGHT_DECAY)
    parser.add_argument("--warmup", type=float, default=WARMUP, help="预热占总步数的比例")
    parser.add_argument("--effective-batch", type=int, choices=(4, 8, 16), default=EFFECTIVE_BATCH)
    parser.add_argument("--micro-batch", type=int, choices=(1, 2, 4, 8, 16), default=2)
    parser.add_argument("--memory-fraction", type=float, default=0.85)
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--resume", action="store_true", help="恢复本数据集的最近训练检查点")
    args = parser.parse_args()
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]*", args.output_prefix):
        parser.error("--output-prefix 必须是目录名，使用字母、数字、下划线或连字符")
    if args.epochs < 1 or not math.isfinite(args.lr) or args.lr <= 0:
        parser.error("--epochs 和 --lr 必须大于 0")
    if not 0 <= args.lora_dropout < 1 or not 0 <= args.warmup <= 1:
        parser.error("--lora-dropout 必须在 [0, 1)，--warmup 必须在 [0, 1]")
    if not math.isfinite(args.weight_decay) or args.weight_decay < 0:
        parser.error("--weight-decay 必须是非负的有限数")
    with use_rocm_delta_solve():
        run_training(args)


def run_training(args):
    epochs = args.epochs
    base_dir = args.base_model_dir if args.base_model_dir.is_absolute() else HERE / args.base_model_dir
    dataset_dir = HERE / args.dataset_dir
    legacy_output = args.output_prefix == ADAPTER.name
    run_name = args.output_prefix.removeprefix(f"{ADAPTER.name}_") or args.output_prefix
    metrics_path = METRICS if legacy_output else HERE / f"train_metrics_{run_name}.json"
    resume_path = RESUME if legacy_output else CACHE / f"lora_training_state_{run_name}.pt"
    checkpoints = {f"ep{epoch}": HERE / f"{args.output_prefix}_ep{epoch}" for epoch in range(1, epochs + 1)}
    lora = LORA | {"lora_dropout": args.lora_dropout}
    device = gpu_device()
    # Leave the Windows desktop enough VRAM to avoid paging training buffers.
    memory_fraction = args.memory_fraction
    torch.cuda.set_per_process_memory_fraction(memory_fraction, device)
    torch.manual_seed(args.seed)
    torch.set_num_threads(min(8, os.cpu_count() or 1))
    tokenizer = AutoTokenizer.from_pretrained(base_dir, local_files_only=True)
    pad = tokenizer.pad_token_id
    if pad is None:
        pad = tokenizer.eos_token_id
    train, train_hash = read_samples(tokenizer, dataset_dir / "train.jsonl", check_wild=not legacy_output)
    val, val_hash = read_samples(tokenizer, dataset_dir / "val.jsonl", check_wild=not legacy_output)
    effective_batch = args.effective_batch
    steps = math.ceil(len(train) / effective_batch)
    total_steps = steps * epochs
    warmup_steps = math.ceil(args.warmup * total_steps)
    config = {"baseModelDir": str(base_dir), "datasetDir": str(dataset_dir), "outputPrefix": args.output_prefix,
              "seed": args.seed, "epochCount": epochs, "stepsPerEpoch": steps, "plannedSteps": total_steps,
              "effectiveBatch": effective_batch, "learningRate": args.lr, "weightDecay": args.weight_decay,
              "scheduler": "cosine", "warmupRatio": args.warmup, "warmupSteps": warmup_steps,
              "gradientCheckpointingUseReentrant": False, "trainSha256": train_hash, "valSha256": val_hash,
              "trainSamples": len(train), "valSamples": len(val), "maxSequenceTokens": max(len(ids) for ids, _ in train + val),
              "lora": lora}
    print(f"已对齐 {len(train)} 条训练、{len(val)} 条验证消息，序列最长 {config['maxSequenceTokens']} token。", flush=True)
    base = load_base(device, base_dir)
    probe = smoke(base, tokenizer, device)
    print(json.dumps(probe, ensure_ascii=False), flush=True)
    adapter, target_modules, params = make_adapter(base, lora)
    optimizer = torch.optim.AdamW(params, lr=args.lr, weight_decay=args.weight_decay, foreach=False, fused=False)
    scheduler = get_cosine_schedule_with_warmup(optimizer, warmup_steps, total_steps)
    micro = min(args.micro_batch, effective_batch)
    report = {"status": "running", "config": config, "hardware": probe | {
        "totalDeviceBytes": torch.cuda.get_device_properties(device).total_memory,
    }, "targetModuleCount": len(target_modules), "targetModuleTypes": sorted({n.rsplit(".", 1)[-1] for n in target_modules}),
              "trainableParameters": sum(p.numel() for p in params), "requestedMicroBatch": micro, "microBatch": micro,
              "epochMetrics": [], "steps": []}
    start_epoch = 0
    if args.resume:
        with torch.serialization.safe_globals([TorchVersion]):
            saved = torch.load(resume_path, map_location="cpu", weights_only=True)
        if saved["report"]["config"] != config:
            raise ValueError("恢复检查点的配置或数据集与本次运行不一致")
        set_peft_model_state_dict(adapter, saved["adapter"])
        optimizer.load_state_dict(saved["optimizer"])
        scheduler.load_state_dict(saved["scheduler"])
        torch.set_rng_state(saved["cpuRng"])
        torch.cuda.set_rng_state(saved["gpuRng"], device=device)
        report, start_epoch = saved["report"], saved["epoch"]
        report["status"] = "running"
        report["hardware"]["torch"] = str(report["hardware"]["torch"])
        micro = min(micro, report["microBatch"])
        print(f"已恢复第 {report['currentStep']} 步的训练检查点。", flush=True)
    else:
        adapter.train()
        t = perf_counter()
        smoke_loss, smoke_tokens, micro = train_batch(base, train[:micro], micro, pad, device, optimizer)
        optimizer.zero_grad(set_to_none=True)
        print(f"LoRA 反向通过，{smoke_tokens} 个监督 token，loss {smoke_loss / smoke_tokens:.5f}，"
              f"耗时 {perf_counter() - t:.1f}s。", flush=True)
        baseline_t = perf_counter()
        with adapter.disable_adapter():
            report["baseValLoss"], micro = evaluate_with_fallback(base, val, micro, pad, device)
        report["baseValSeconds"] = round(perf_counter() - baseline_t, 3)
        print(f"基座验证 loss {report['baseValLoss']:.5f}，耗时 {report['baseValSeconds']:.1f}s", flush=True)
    print(f"仅训练文本层的 {report['targetModuleCount']} 个投影，{report['trainableParameters']:,} 个 LoRA 参数。"
          f" 共 {total_steps} 步，初始 micro batch {micro}。", flush=True)
    torch.cuda.empty_cache()
    report.update(deltaSolver="rocm-fp32-unit-lower-block", microBatch=micro, allocatorMemoryFraction=memory_fraction,
                  assistantLogitBatch=LOGIT_BATCH)
    record_memory(report, device)
    write_json(metrics_path, report)
    partial_seconds = report.get("currentEpochSeconds", 0)
    prior_seconds = sum(x["seconds"] for x in report["epochMetrics"]) + partial_seconds
    started = perf_counter()
    for epoch in range(start_epoch + 1, epochs + 1):
        epoch_start = perf_counter()
        epoch_memory = report.pop("currentEpochMemory", {})
        torch.cuda.reset_peak_memory_stats(device)
        adapter.train()
        order = list(range(len(train)))
        random.Random(args.seed + epoch).shuffle(order)
        completed = report["steps"][(epoch - 1) * steps:]
        train_total = sum(row["loss"] * row["assistantTokens"] for row in completed)
        train_tokens = sum(row["assistantTokens"] for row in completed)
        offsets = range(len(completed) * effective_batch, len(order), effective_batch)
        for index, offset in enumerate(offsets, len(completed) + 1):
            step_start = perf_counter()
            batch = [train[i] for i in order[offset:offset + effective_batch]]
            loss_sum, tokens, micro = train_batch(base, batch, micro, pad, device, optimizer)
            if not math.isfinite(loss_sum):
                raise RuntimeError(f"训练 loss 非有限，epoch {epoch} step {index}")
            grad_norm = nn.utils.clip_grad_norm_(params, 1.0, error_if_nonfinite=True, foreach=False)
            lr = optimizer.param_groups[0]["lr"]
            optimizer.step()
            scheduler.step()
            loss = loss_sum / tokens
            train_total += loss_sum
            train_tokens += tokens
            global_step = (epoch - 1) * steps + index
            report["steps"].append(dict(step=global_step, epoch=epoch, loss=loss, lr=lr, gradNorm=grad_norm.item(),
                                        assistantTokens=tokens, seconds=round(perf_counter() - step_start, 3)))
            if index == 1 or index % 5 == 0:
                record_memory(report, device)
                record_memory(epoch_memory, device)
                report.update(microBatch=micro, currentStep=global_step, currentEpochMemory=epoch_memory,
                              currentEpochSeconds=round(partial_seconds + perf_counter() - epoch_start, 3))
                if index % 10 == 0:
                    save_resume(resume_path, epoch - 1, adapter, optimizer, scheduler, report, device)
                write_json(metrics_path, report)
                print(f"epoch {epoch}/{epochs} step {global_step}/{total_steps} loss {loss:.5f} lr {lr:.3g} "
                      f"{report['steps'][-1]['seconds']:.2f}s，累计 {perf_counter() - started:.1f}s", flush=True)
        optimizer.zero_grad(set_to_none=True)
        torch.cuda.empty_cache()
        val_start = perf_counter()
        val_loss, micro = evaluate_with_fallback(base, val, micro, pad, device)
        val_seconds = round(perf_counter() - val_start, 3)
        checkpoint_path = checkpoints[f"ep{epoch}"]
        save_adapter(adapter, tokenizer, checkpoint_path)
        record_memory(epoch_memory, device)
        epoch_report = dict(epoch=epoch, trainLoss=train_total / train_tokens, valLoss=val_loss,
                            assistantTokens=train_tokens, seconds=round(partial_seconds + perf_counter() - epoch_start, 3),
                            valSeconds=val_seconds, microBatch=micro, checkpoint=checkpoint_path.name, **epoch_memory)
        partial_seconds = 0
        report.pop("currentEpochSeconds", None)
        report.pop("currentEpochMemory", None)
        report["epochMetrics"].append(epoch_report)
        record_memory(report, device)
        report.update(microBatch=micro, currentStep=epoch * steps)
        if val_loss < report.get("bestValLoss", math.inf):
            if legacy_output:
                save_adapter(adapter, tokenizer, ADAPTER)
            report.update(bestEpoch=epoch, bestValLoss=val_loss)
        save_resume(resume_path, epoch, adapter, optimizer, scheduler, report, device)
        torch.cuda.empty_cache()
        write_json(metrics_path, report)
        print(json.dumps(epoch_report, ensure_ascii=False), flush=True)
    report["trainingSeconds"] = round(prior_seconds + perf_counter() - started, 3)
    report["status"] = "trained"
    write_json(metrics_path, report)
    if legacy_output:
        set_peft_model_state_dict(adapter, load_file(ADAPTER / "adapter_model.safetensors"))
        report["comparison"] = compare(adapter, tokenizer, device)
    else:
        comparison_path = HERE / f"{run_name}_ab_comparison.json"
        compare_wild(adapter, tokenizer, device, checkpoints, comparison_path, base_name=base_dir.name)
        report["comparisonFile"] = comparison_path.name
    record_memory(report, device)
    report["status"] = "complete"
    write_json(metrics_path, report)
    resume_path.unlink(missing_ok=True)
    print(f"训练结束，最佳 epoch {report['bestEpoch']}，验证 loss {report['bestValLoss']:.5f}。", flush=True)


if __name__ == "__main__":
    main()

