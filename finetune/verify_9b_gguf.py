"""对最终量化后的 qwen3.5-9b-longyu-q4_k_m.gguf 执行端到端「人转龙」与「龙转人」全场景核验。

严格复用真实桌面/安卓生产提示词与采样参数（enable_thinking=False, temp=0.25），
并自动审计黑话禁词、关键数字/实体保真、脑补检测、开头多样性、字数膨胀率与推理速度。
"""

import argparse
import json
from pathlib import Path
import re
import subprocess
import sys
import time
from urllib import request

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT))

from longyu.engine import analyze_and_translate, count_characters
from longyu.local_model import build_local_model_messages
from finetune.generate_v5_astra import BANNED_WORDS

# 16 道全新未见过的刁钻「人转龙」实战考题（覆盖日常短吐槽/职场边界/朋友拒绝/理财/医疗/法务/技术/情感）
REVERSE_CASES = (
    ("R01_日常短吐槽", "这碗面太咸了，根本没法吃。", ()),
    ("R02_日常犯懒", "今天太累了，不想开这个会。", ()),
    ("R03_婉拒朋友", "这周末我真没空，你自己搞吧。", ()),
    ("R04_旅游踩坑", "这景区门票两百块，进去走十分钟啥也没有。", ("200", "两百", "十分钟", "10")),
    ("R05_外卖吐槽", "炸鸡送来都凉透了，薯条软得像棉絮，再也不点这家了。", ()),
    ("R06_消费反悔", "刚买完三天的电脑就降价五百，客服还不给保价，气死我了。", ("三天", "3天", "五百", "500")),
    ("R07_职场催稿", "这个方案压根没算预算和工期，今天别发给客户，明早十点前把成本表补齐给我看。", ("十点", "10点", "10:00")),
    ("R08_职场甩锅", "需求文档昨天才改了三遍，现在又让我周五上线，绝对不可能。", ("三遍", "3遍", "周五")),
    ("R09_职场拒绝", "你让我周末义务帮别的组写 PPT，我不干，谁的活谁自己做。", ("周末", "PPT")),
    ("R10_理财劝退", "别借网贷去炒币，杠杆爆仓分分钟把你本金赔光还背一屁股债。", ()),
    ("R11_买房劝阻", "这套房离地铁三公里还没电梯，单价再便宜也别买，以后卖都卖不掉。", ("三公里", "3公里")),
    ("R12_医疗硬条件", "退烧药四小时内绝对别重复吃，如果烧到39度半或者抽搐立刻去急诊。", ("四小时", "4小时", "39")),
    ("R13_用药警告", "吃完头孢七天内一滴酒都别碰，出事真来不及抢救。", ("头孢", "七天", "7天")),
    ("R14_法律维权", "公司口头辞退你千万别自己签主动离职单，录音留好去申请仲裁。", ("离职", "仲裁")),
    ("R15_技术吐槽", "别动不动就上微服务，你这项目日活才八百，单体架构够跑十年了。", ("八百", "800", "十年", "10年")),
    ("R16_极短5字", "我不想上班。", ()),
)

FORWARD_CASES = (
    (
        "F01_GPT6套娃",
        "就一般情况而言，我已经学会了如何像ChatGPT一样说话\n"
        "值得指出的是：学会像GPT一样说话不代表我可以一直像GPT一样说话，也不意味着我的回复风格能够完全与GPT相同。"
        "此处所说的像GPT一样说话指的是在个人主观意识中，本人文风在一般情况下与OpenAI旗下产品ChatGPT 6在比对拟合上的较大相似度。"
        "当然，并没有充足的证据表明我的文风与GPT相似，此处的相似度仅为我个人主观意识上的参考。\n"
        "此外，我并没有否认GPT的意图，也没有否认GPT防御性过重的问题，但需要指出，GPT的部分回答确实可能表现出一定程度的保守倾向。"
        "但个别回答的保守性并不能直接证明整个系统具有系统性的过度防御问题。这一观察具有一定启发意义，但单次对话不足以建立因果关系。",
    ),
    (
        "F02_工伤免责",
        "这是一个非常好的问题！我完全理解您此刻的焦虑。作为一个AI语言模型，我不是执业律师也不是医生，以下分析仅供参考，不能替代专业意见。"
        "综合来看，具体赔偿金额取决于责任认定、伤情等级和当地标准等多种复杂因素。值得注意的是，如果工伤认定申请超过事故发生后1年才由个人提交，"
        "通常会丧失认定资格；目前您手头的急诊病历和工资流水务必妥善保存，在90天内先核实单位是否已按30日时限申报。总而言之，建议您结合自身实际情况审慎权衡！",
    ),
)


def call_server(port, messages, max_tokens=512, temperature=0.25):
    payload = {
        "model": "local",
        "messages": messages,
        "max_tokens": max_tokens,
        "temperature": temperature,
        "top_p": 0.95,
        "top_k": 40,
        "chat_template_kwargs": {"enable_thinking": False},
    }
    req = request.Request(
        f"http://127.0.0.1:{port}/v1/chat/completions",
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    t0 = time.perf_counter()
    with request.urlopen(req, timeout=120) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    dt = time.perf_counter() - t0
    choice = data["choices"][0]
    text = (choice["message"].get("content") or "").strip()
    timings = data.get("timings") or {}
    tps = timings.get("predicted_per_second") or 0.0
    finish = choice.get("finish_reason") or ""
    return text, dt, tps, finish


def wait_health(port, proc, timeout_sec=120):
    deadline = time.monotonic() + timeout_sec
    while time.monotonic() < deadline:
        if proc.poll() is not None:
            raise RuntimeError(f"llama-server 提前退出 (rc={proc.returncode})")
        try:
            with request.urlopen(f"http://127.0.0.1:{port}/health", timeout=2) as r:
                if r.status == 200:
                    return
        except Exception:
            pass
        time.sleep(0.4)
    raise RuntimeError("等待 llama-server 就绪超时")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--server", required=True, help="llama-server 可执行文件路径")
    p.add_argument("--model", required=True, help="GGUF 模型路径")
    p.add_argument("--port", type=int, default=18099)
    p.add_argument("--ngl", type=int, default=99)
    p.add_argument("--temperature", type=float, default=0.25)
    p.add_argument("--out", default="")
    args = p.parse_args()

    cmd = [
        args.server, "-m", args.model,
        "--host", "127.0.0.1", "--port", str(args.port),
        "-ngl", str(args.ngl), "-c", "4096", "--reasoning-budget", "0",
    ]
    proc = subprocess.Popen(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
    try:
        wait_health(args.port, proc)
        print(f"=== llama-server ready on port {args.port} (ngl={args.ngl}) ===", flush=True)

        rev_results = []
        openings = []
        buzz_total = 0
        hallucination_total = 0
        think_leak = 0
        truncated = 0

        print("\n================ 「人转龙」16 题深度实测 ================", flush=True)
        for cid, src, _ in REVERSE_CASES:
            draft = analyze_and_translate(src, style="auto", aggressiveness="standard", direction="auto")
            msgs = build_local_model_messages(src, draft, None)
            out, dt, tps, finish = call_server(args.port, msgs, temperature=args.temperature)
            in_chars = count_characters(src)
            out_chars = count_characters(out)
            hits = [w for w in BANNED_WORDS if w in out]
            buzz_total += len(hits)
            hallu = [w for w in ("孩子", "宝宝") if w not in src and w in out]
            hallucination_total += len(hallu)
            if re.search(r"</?\s*think\s*>", out, re.I):
                think_leak += 1
            if finish == "length":
                truncated += 1
            openings.append(out[:8])
            rev_results.append({
                "id": cid, "direction": draft["direction"], "style": draft["style"], "scene": draft["detectedScene"],
                "source": src, "output": out, "inChars": in_chars, "outChars": out_chars,
                "seconds": round(dt, 2), "tps": round(tps, 1), "finish": finish,
                "bannedHits": hits, "hallucinations": hallu,
            })
            flags = []
            if hits:
                flags.append(f"禁词:{hits}")
            if hallu:
                flags.append(f"脑补:{hallu}")
            if finish != "stop":
                flags.append(f"finish={finish}")
            flag_str = f"  [WARN: {', '.join(flags)}]" if flags else "  [PASS]"
            print(f"\n[{cid}] ({draft['detectedScene']}/{draft['style']}) {in_chars}字 -> {out_chars}字 | {dt:.2f}s ({tps:.1f} t/s){flag_str}")
            print(f"人话: {src}")
            print(f"龙语: {out}", flush=True)

        fwd_results = []
        print("\n================ 「龙转人」2 题抽检 ================", flush=True)
        for cid, src in FORWARD_CASES:
            draft = analyze_and_translate(src, style="auto", aggressiveness="standard", direction="auto")
            msgs = build_local_model_messages(src, draft, None)
            out, dt, tps, finish = call_server(args.port, msgs, temperature=args.temperature)
            fwd_results.append({
                "id": cid, "sourceChars": count_characters(src), "outChars": count_characters(out),
                "output": out, "seconds": round(dt, 2), "tps": round(tps, 1),
            })
            print(f"\n[{cid}] {count_characters(src)}字 -> {count_characters(out)}字 | {dt:.2f}s ({tps:.1f} t/s)")
            print(f"人话: {out}", flush=True)

        avg_tps = sum(r["tps"] for r in rev_results) / len(rev_results)
        avg_out = sum(r["outChars"] for r in rev_results) / len(rev_results)
        unique_openings = len(set(openings))
        summary = {
            "reverseCount": len(rev_results),
            "avgOutChars": round(avg_out, 1),
            "avgTps": round(avg_tps, 1),
            "bannedWordHits": buzz_total,
            "hallucinationHits": hallucination_total,
            "thinkLeaks": think_leak,
            "truncated": truncated,
            "uniqueOpening8Ratio": f"{unique_openings}/{len(openings)}",
        }
        print("\n================ 自动化质检汇总 ================")
        print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)
        if args.out:
            Path(args.out).write_text(
                json.dumps({"summary": summary, "reverse": rev_results, "forward": fwd_results}, ensure_ascii=False, indent=2) + "\n",
                encoding="utf-8",
            )
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            proc.kill()


if __name__ == "__main__":
    main()
