"""在 RX 9070 XT 上核查 ROCm 运算及 Qwen3.5-2B 的纯文本生成。"""

import argparse
import os
from pathlib import Path
import re
import sys
from time import perf_counter


ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parent))


def configure_cache():
    cache = ROOT / ".cache"
    cache.mkdir(exist_ok=True)
    for name in ("PIP_CACHE_DIR", "HF_HOME", "HUGGINGFACE_HUB_CACHE", "TMP", "TEMP", "TMPDIR",
                 "XDG_CACHE_HOME", "TORCH_HOME", "TRITON_CACHE_DIR", "HF_XET_CACHE",
                 "TORCHINDUCTOR_CACHE_DIR", "PYTORCH_KERNEL_CACHE_PATH", "MIOPEN_CUSTOM_CACHE_DIR",
                 "MIOPEN_USER_DB_PATH", "AMD_COMGR_CACHE_DIR"):
        os.environ[name] = str(cache)
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["HF_HUB_DISABLE_TELEMETRY"] = "1"
    sys.dont_write_bytecode = True


def test_gpu(torch):
    print(f"PyTorch {torch.__version__}，HIP {torch.version.hip}，可用 {torch.cuda.is_available()}", flush=True)
    if not torch.version.hip or not torch.cuda.is_available():
        raise RuntimeError("未检测到可用的 ROCm 设备。")
    device = torch.cuda.get_device_properties(0)
    if "RX 9070 XT" not in device.name:
        names = [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())]
        raise RuntimeError(f"设备 0 不是 RX 9070 XT。可见设备 {names}。")
    print(f"设备 0 {device.name}，架构 {device.gcnArchName}，总显存 {device.total_memory / 2**30:.2f} GiB", flush=True)
    torch.manual_seed(3512)
    a = torch.randn((512, 512), device="cuda", dtype=torch.bfloat16, requires_grad=True)
    b = torch.randn_like(a, requires_grad=True)
    c = a @ b
    loss = c.float().square().mean()
    loss.backward()
    torch.cuda.synchronize()
    if c.dtype != torch.bfloat16 or any(t.grad is None or not torch.isfinite(t.grad).all().item() for t in (a, b)):
        raise RuntimeError("BF16 矩阵乘法或梯度校验失败。")
    print(f"BF16 矩阵乘法及反向传播通过，损失值 {loss.item():.5f}。", flush=True)


def show_memory(torch, phase):
    free, total = torch.cuda.mem_get_info()
    allocated = torch.cuda.memory_allocated() / 2**30
    reserved = torch.cuda.memory_reserved() / 2**30
    peak = torch.cuda.max_memory_allocated() / 2**30
    print(f"{phase}显存：PyTorch 已分配 {allocated:.2f} GiB，已保留 {reserved:.2f} GiB，"
          f"峰值分配 {peak:.2f} GiB，设备可用 {free / 2**30:.2f}/{total / 2**30:.2f} GiB。", flush=True)


def test_model(torch):
    import transformers
    from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer, Qwen3_5ForConditionalGeneration

    from longyu.prompts import translation_draft, translation_messages

    base_dir = ROOT / "base_model"
    config = AutoConfig.from_pretrained(base_dir, local_files_only=True, trust_remote_code=False)
    architecture = "Qwen3_5ForConditionalGeneration"
    if config.model_type != "qwen3_5" or architecture not in config.architectures:
        raise RuntimeError(f"基座配置与预期不符：{config.model_type} {config.architectures}")
    print(f"Transformers {transformers.__version__}，已导入 {AutoModelForCausalLM.__name__}，"
          f"解析到 {config.model_type} / {architecture}。", flush=True)
    source_text = "考虑到整体排期还有一定不确定性，我们暂时无法确认上线时间。请周五18:00前把测试报告发给我。"
    draft = translation_draft(source_text, "plain", "standard", None, "to_plain")
    messages = translation_messages(source_text, draft, None, compact=True)
    tokenizer = AutoTokenizer.from_pretrained(base_dir, local_files_only=True, trust_remote_code=False)
    inputs = tokenizer.apply_chat_template(messages, tokenize=True, add_generation_prompt=True,
                                           enable_thinking=False, return_dict=True, return_tensors="pt").to("cuda")
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    show_memory(torch, "加载前")
    started = perf_counter()
    model = Qwen3_5ForConditionalGeneration.from_pretrained(
        base_dir, local_files_only=True, dtype=torch.bfloat16, device_map={"": "cuda:0"},
    ).eval()
    model.model.visual.requires_grad_(False)
    cuda_parameters = {p.device.type for p in model.parameters()}
    if model.dtype != torch.bfloat16 or cuda_parameters != {"cuda"}:
        raise RuntimeError(f"预期全部参数驻留 GPU 且以 BF16 加载，实测 {model.dtype} {cuda_parameters}。")
    torch.cuda.synchronize()
    print(f"BF16 基座加载完成，耗时 {perf_counter() - started:.2f} 秒。", flush=True)
    show_memory(torch, "加载后")
    started = perf_counter()
    with torch.inference_mode():
        output = model.generate(**inputs, max_new_tokens=64, do_sample=False)
    torch.cuda.synchronize()
    generated = output[0, inputs.input_ids.shape[-1]:]
    answer = tokenizer.decode(generated, skip_special_tokens=True).strip()
    if not re.search(r"[\u3400-\u9fff]", answer) or re.search(r"<\s*/?\s*think\b", answer, re.I):
        raise RuntimeError(f"关闭思考后的输出缺少有效中文：{answer!r}")
    print(f"生成 {len(generated)} 个词元，耗时 {perf_counter() - started:.2f} 秒。", flush=True)
    print(f"原文：{source_text}\n实测译文：{answer}", flush=True)
    show_memory(torch, "生成后")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gpu-only", action="store_true", help="只测显卡矩阵乘法与反向传播")
    args = parser.parse_args()
    configure_cache()
    import torch

    test_gpu(torch)
    if not args.gpu_only:
        test_model(torch)


if __name__ == "__main__":
    main()
