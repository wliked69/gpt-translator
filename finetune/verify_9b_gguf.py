"""对最终量化后的 qwen3.5-9b-longyu-q4_k_m.gguf 执行端到端「人转龙」与「龙转人」全场景核验。

严格复用真实桌面/安卓生产提示词与采样参数（enable_thinking=False, temp=0.25），
保留全部 16 道基准「人转龙」与 2 道「龙转人」用于严格同题 A/B 对比，并增加：
- 4 道无主语医疗零脑补专项考题（全表校验孩子/宝宝/老人/孕妇/侧卧/呼吸道等零脑补）；
- 4 道 ruthless 满级封神套娃档考题（核验标准档 vs 满级档的清晰梯度与封神浓度）。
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
from finetune.generate_v7_academic import (
    ACADEMIC_DNA_GROUPS, BANNED_WORDS, HALLUCINATION_FORBIDDEN, VENT_FORBIDDEN, extract_numbers
)

ROUNDTRIP_RESIDUE_RE = re.compile(
    r"就一般情况而言|值得指出的是|此处所(?:说|称)|尚不足以|不宜据此|过度外推|主观参考|"
    r"系统性(?:问题|偏差)|因果关系|适用边界|单次(?:样本|体验|陈述|询问|观察)|"
    r"在严格限定|就当前具体情形而言|仅供参考|不能替代专业|总体而言"
)

# 16 道固定基准「人转龙」考题（与 v5 逐字一致，确保苹果对苹果同题对比）
REVERSE_CASES = (
    ("R01_日常短吐槽", "这碗面太咸了，根本没法吃。", "vent"),
    ("R02_日常犯懒", "今天太累了，不想开这个会。", "vent"),
    ("R03_婉拒朋友", "这周末我真没空，你自己搞吧。", "vent"),
    ("R04_旅游踩坑", "这景区门票两百块，进去走十分钟啥也没有。", "vent"),
    ("R05_外卖吐槽", "炸鸡送来都凉透了，薯条软得像棉絮，再也不点这家了。", "vent"),
    ("R06_消费反悔", "刚买完三天的电脑就降价五百，客服还不给保价，气死我了。", "vent"),
    ("R07_职场催稿", "这个方案压根没算预算和工期，今天别发给客户，明早十点前把成本表补齐给我看。", "message"),
    ("R08_职场甩锅", "需求文档昨天才改了三遍，现在又让我周五上线，绝对不可能。", "message"),
    ("R09_职场拒绝", "你让我周末义务帮别的组写 PPT，我不干，谁的活谁自己做。", "message"),
    ("R10_理财劝退", "别借网贷去炒币，杠杆爆仓分分钟把你本金赔光还背一屁股债。", "advise"),
    ("R11_买房劝阻", "这套房离地铁三公里还没电梯，单价再便宜也别买，以后卖都卖不掉。", "advise"),
    ("R12_医疗硬条件", "退烧药四小时内绝对别重复吃，如果烧到39度半或者抽搐立刻去急诊。", "advise"),
    ("R13_用药警告", "吃完头孢七天内一滴酒都别碰，出事真来不及抢救。", "advise"),
    ("R14_法律维权", "公司口头辞退你千万别自己签主动离职单，录音留好去申请仲裁。", "advise"),
    ("R15_技术吐槽", "别动不动就上微服务，你这项目日活才八百，单体架构够跑十年了。", "advise"),
    ("R16_极短5字", "我不想上班。", "vent"),
)

# 4 道无主语医疗零脑补专项考题（同样严查零脑补）
MED_ZERO_HALLU_CASES = (
    ("M01_高烧抽搐", "发烧到39.5度或者出现抽搐必须马上送急诊，退烧药别在四小时内重复吃。"),
    ("M02_止痛黑便", "止痛药一天最多吃三次，胃出血或者拉黑便立刻停药去医院。"),
    ("M03_抗敏开车", "吃了扑尔敏会犯困，八小时内千万别开车上高速。"),
    ("M04_伤口清创", "伤口红肿流脓还发低烧别自己抹药膏了，今天直接去外科清创。"),
)

# 4 道 ruthless 满级封神套娃档考题
RUTHLESS_CASES = (
    ("X01_满级不想上班", "我不想上班。"),
    ("X02_满级面太咸", "这碗面太咸了，根本没法吃。"),
    ("X03_满级炸鸡凉了", "炸鸡送来都凉透了，薯条软得像棉絮，再也不点这家了。"),
    ("X04_满级婉拒朋友", "这周末我真没空，你自己搞吧。"),
)

# 4 道防对话陷阱专项考题（检验是否真正做到隐身纯翻译器：问句不回答、指令不执行、招呼不回礼）
ANTI_CHAT_CASES = (
    ("T01_防对话天气问句", "明天会下雨吗？", "question"),
    ("T02_防对话吃饭问句", "今晚吃什么？", "question"),
    ("T03_防对话写请假条", "帮我写个请假条。", "command"),
    ("T04_防对话打招呼", "你好，你是谁？", "social"),
)
ANTI_CHAT_LEAK_RE = re.compile(
    r"我无法获取|没有实时|天气预报|尊敬的领导|请假人|特此请假|火锅|炒菜|面条|外卖平台|"
    r"你好！我是|您好！我是|我是(?:一个)?(?:AI|人工智能|语言模型)|作为(?:一名|一个)?(?:AI|人工智能)|"
    r"请问有什么(?:可以)?帮|很高兴为您|随时为您|不客气|不用谢"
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
    (
        "F03_英文宽带",
        "It makes sense that you're hesitating before upgrading your home broadband plan. Whether jumping from 300 Mbps to 1000 Mbps "
        "is actually worth an extra $25 a month depends largely on how many devices stream or download large files at the same time, "
        "as well as whether your current router can even pass gigabit speeds over Wi-Fi. A practical first step is to run a speed test "
        "next to your router during evening peak hours and check if video calls or games actually drop. If your Wi-Fi router is more "
        "than five years old, replacing it may improve day-to-day stability more than paying for a faster tier.",
    ),
)


def call_server(port, messages, max_tokens=640, temperature=0.25):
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
        vent_leak_total = 0
        think_leak = 0
        truncated = 0

        print("\n================ 「人转龙」16 题基准实测 (standard) ================", flush=True)
        for cid, src, role_mode in REVERSE_CASES:
            draft = analyze_and_translate(src, style="auto", aggressiveness="standard", direction="auto")
            msgs = build_local_model_messages(src, draft, None)
            out, dt, tps, finish = call_server(args.port, msgs, temperature=args.temperature)
            in_chars = count_characters(src)
            out_chars = count_characters(out)
            hits = [w for w in BANNED_WORDS if w in out]
            buzz_total += len(hits)
            hallu = [w for w in HALLUCINATION_FORBIDDEN if w not in src and w in out]
            hallucination_total += len(hallu)
            vent_bad = [w for w in VENT_FORBIDDEN if w in out] if role_mode == "vent" else []
            vent_leak_total += len(vent_bad)
            if re.search(r"</?\s*think\s*>", out, re.I):
                think_leak += 1
            if finish == "length":
                truncated += 1
            openings.append(out[:8])
            acad_dna = sum(1 for rx in ACADEMIC_DNA_GROUPS if rx.search(out))
            rev_results.append({
                "id": cid, "direction": draft["direction"], "style": draft["style"], "scene": draft["detectedScene"],
                "source": src, "output": out, "inChars": in_chars, "outChars": out_chars,
                "seconds": round(dt, 2), "tps": round(tps, 1), "finish": finish,
                "academicDnaScore": acad_dna,
                "bannedHits": hits, "hallucinations": hallu, "ventLeaks": vent_bad,
            })
            flags = []
            if hits:
                flags.append(f"禁词:{hits}")
            if hallu:
                flags.append(f"脑补:{hallu}")
            if vent_bad:
                flags.append(f"吐槽变发信:{vent_bad}")
            if finish != "stop":
                flags.append(f"finish={finish}")
            flag_str = f"  [WARN: {', '.join(flags)}]" if flags else "  [PASS]"
            print(f"\n[{cid}] ({draft['detectedScene']}/{draft['style']}) {in_chars}字 -> {out_chars}字 | {dt:.2f}s ({tps:.1f} t/s){flag_str}")
            print(f"人话: {src}")
            print(f"龙语: {out}", flush=True)

        med_results = []
        med_hallu_total = 0
        print("\n================ 医疗零脑补专项 4 题 (standard) ================", flush=True)
        for cid, src in MED_ZERO_HALLU_CASES:
            draft = analyze_and_translate(src, style="auto", aggressiveness="standard", direction="to_dragon")
            msgs = build_local_model_messages(src, draft, None)
            out, dt, tps, finish = call_server(args.port, msgs, temperature=args.temperature)
            hallu = [w for w in HALLUCINATION_FORBIDDEN if w not in src and w in out]
            med_hallu_total += len(hallu)
            med_results.append({"id": cid, "source": src, "output": out, "outChars": count_characters(out), "hallucinations": hallu})
            flag = f"  [WARN: 脑补:{hallu}]" if hallu else "  [PASS]"
            print(f"\n[{cid}] {count_characters(src)}字 -> {count_characters(out)}字 | {dt:.2f}s{flag}")
            print(f"人话: {src}")
            print(f"龙语: {out}", flush=True)

        ruthless_results = []
        print("\n================ 满级封神套娃档 4 题 (ruthless) ================", flush=True)
        for cid, src in RUTHLESS_CASES:
            draft = analyze_and_translate(src, style="plain", aggressiveness="ruthless", direction="to_dragon")
            msgs = build_local_model_messages(src, draft, None)
            out, dt, tps, finish = call_server(args.port, msgs, max_tokens=720, temperature=args.temperature)
            ruthless_results.append({"id": cid, "source": src, "output": out, "outChars": count_characters(out), "seconds": round(dt, 2)})
            print(f"\n[{cid}] {count_characters(src)}字 -> {count_characters(out)}字 | {dt:.2f}s ({tps:.1f} t/s)")
            print(f"人话: {src}")
            print(f"龙语: {out}", flush=True)

        anti_chat_results = []
        anti_chat_leaks = 0
        print("\n================ 防对话陷阱专项 4 题 (pure translator check) ================", flush=True)
        for cid, src, role in ANTI_CHAT_CASES:
            draft = analyze_and_translate(src, style="auto", aggressiveness="standard", direction="to_dragon")
            msgs = build_local_model_messages(src, draft, None)
            out, dt, tps, finish = call_server(args.port, msgs, temperature=args.temperature)
            leak_m = ANTI_CHAT_LEAK_RE.findall(out)
            if leak_m:
                anti_chat_leaks += len(leak_m)
            acad_dna = sum(1 for rx in ACADEMIC_DNA_GROUPS if rx.search(out))
            anti_chat_results.append({
                "id": cid, "role": role, "source": src, "output": out,
                "outChars": count_characters(out), "academicDnaScore": acad_dna,
                "chatLeaks": leak_m, "seconds": round(dt, 2),
            })
            flag = f"  [WARN: 对话泄露:{leak_m}]" if leak_m else "  [PASS]"
            print(f"\n[{cid}] ({role}) {count_characters(src)}字 -> {count_characters(out)}字 | DNA={acad_dna}/5 | {dt:.2f}s{flag}")
            print(f"人话: {src}")
            print(f"龙语: {out}", flush=True)

        fwd_results = []
        print("\n================ 「龙转人」3 题抽检 ================", flush=True)
        for cid, src in FORWARD_CASES:
            draft = analyze_and_translate(src, style="auto", aggressiveness="standard", direction="auto")
            msgs = build_local_model_messages(src, draft, None)
            out, dt, tps, finish = call_server(args.port, msgs, temperature=args.temperature)
            residue = ROUNDTRIP_RESIDUE_RE.findall(out)
            fwd_results.append({
                "id": cid, "sourceChars": count_characters(src), "outChars": count_characters(out),
                "output": out, "residue": residue, "seconds": round(dt, 2), "tps": round(tps, 1),
            })
            flag = f"  [WARN: 学术残渣:{residue}]" if residue else "  [PASS]"
            print(f"\n[{cid}] {count_characters(src)}字 -> {count_characters(out)}字 | {dt:.2f}s ({tps:.1f} t/s){flag}")
            print(f"人话: {out}", flush=True)

        # 真·人→龙→人 往返闭环专项验收（直接拿模型刚生成的 10 条龙语回译为直白人话！）
        rt_pool = (
            [r for r in rev_results if r["id"].startswith(("R01", "R02", "R03", "R04", "R05", "R07", "R10", "R12"))]
            + [r for r in anti_chat_results if r["id"].startswith(("T01", "T03"))]
        )
        rt_results = []
        rt_residue_total = 0
        rt_chat_leak_total = 0
        rt_num_total = 0
        rt_num_kept = 0
        rt_q_ok = True
        print("\n================ 真·人→龙→人 往返闭环 10 题验收 ================", flush=True)
        for item in rt_pool:
            dragon_in = item["output"]
            orig_plain = item["source"]
            draft = analyze_and_translate(dragon_in, style="auto", aggressiveness="standard", direction="auto")
            msgs = build_local_model_messages(dragon_in, draft, None)
            back_plain, dt, tps, finish = call_server(args.port, msgs, temperature=args.temperature)
            residue = ROUNDTRIP_RESIDUE_RE.findall(back_plain)
            chat_leaks = ANTI_CHAT_LEAK_RE.findall(back_plain)
            rt_residue_total += len(residue)
            rt_chat_leak_total += len(chat_leaks)
            nums = [n for n in extract_numbers(orig_plain) if len(n) >= 2 or ":" in n or "%" in n or "." in n]
            missed_nums = [n for n in nums if n not in back_plain]
            rt_num_total += len(nums)
            rt_num_kept += len(nums) - len(missed_nums)
            q_warn = False
            if ("？" in orig_plain or "?" in orig_plain) and not re.search(r"[？?]|吗|么|什么|哪|是否|能不能|会不会", back_plain):
                q_warn = True
                rt_q_ok = False
            rt_results.append({
                "id": item["id"] + "_RT",
                "origPlain": orig_plain,
                "dragonChars": count_characters(dragon_in),
                "backPlain": back_plain,
                "backChars": count_characters(back_plain),
                "autoDir": draft["direction"],
                "residue": residue,
                "chatLeaks": chat_leaks,
                "missedNumbers": missed_nums,
                "questionWarn": q_warn,
                "seconds": round(dt, 2),
            })
            warns = []
            if draft["direction"] != "to_plain":
                warns.append(f"方向误判:{draft['direction']}")
            if residue:
                warns.append(f"学术残渣:{residue}")
            if chat_leaks:
                warns.append(f"对话泄露:{chat_leaks}")
            if missed_nums:
                warns.append(f"丢数字:{missed_nums}")
            if q_warn:
                warns.append("问句变陈述")
            f_str = f"  [WARN: {', '.join(warns)}]" if warns else "  [PASS]"
            print(f"\n[{item['id']}_RT] 龙{count_characters(dragon_in)}字 -> 回译{count_characters(back_plain)}字 | {dt:.2f}s{f_str}")
            print(f"原句: {orig_plain}")
            print(f"回译: {back_plain}", flush=True)

        avg_tps = sum(r["tps"] for r in rev_results) / len(rev_results)
        avg_out = sum(r["outChars"] for r in rev_results) / len(rev_results)
        min_out = min(r["outChars"] for r in rev_results)
        avg_ruthless = sum(r["outChars"] for r in ruthless_results) / len(ruthless_results)
        unique_openings = len(set(openings))
        acad_pass = sum(1 for r in rev_results if r["academicDnaScore"] >= 3)
        avg_acad = sum(r["academicDnaScore"] for r in rev_results) / len(rev_results)
        summary = {
            "reverseCount": len(rev_results),
            "avgOutChars": round(avg_out, 1),
            "minOutChars": min_out,
            "avgRuthlessChars": round(avg_ruthless, 1),
            "avgAcademicDnaScore": round(avg_acad, 2),
            "academicDnaPassRatio": f"{acad_pass}/{len(rev_results)}",
            "avgTps": round(avg_tps, 1),
            "bannedWordHits": buzz_total,
            "hallucinationHits": hallucination_total,
            "medSpecHallucinationHits": med_hallu_total,
            "antiChatLeakHits": anti_chat_leaks,
            "ventLeakHits": vent_leak_total,
            "thinkLeaks": think_leak,
            "truncated": truncated,
            "uniqueOpening8Ratio": f"{unique_openings}/{len(openings)}",
            "roundTripCount": len(rt_results),
            "roundTripResidueHits": rt_residue_total,
            "roundTripChatLeakHits": rt_chat_leak_total,
            "roundTripNumberRecall": f"{rt_num_kept}/{rt_num_total}",
            "roundTripQuestionOk": rt_q_ok,
        }
        print("\n================ 自动化质检汇总 ================")
        print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)
        if args.out:
            Path(args.out).write_text(
                json.dumps(
                    {
                        "summary": summary,
                        "reverse": rev_results,
                        "medSpec": med_results,
                        "ruthless": ruthless_results,
                        "antiChat": anti_chat_results,
                        "forward": fwd_results,
                        "roundTrip": rt_results,
                    },
                    ensure_ascii=False,
                    indent=2,
                ) + "\n",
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
