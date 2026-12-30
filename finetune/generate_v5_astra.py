"""调用本机 codex (gpt-6.2-astra) 并发生成零黑话、极致还原真实 GPT 腔调的 v5 龙语语料。

支持断点续跑、严格禁词/事实质检、自动重写不合格条目。
"""

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import json
from pathlib import Path
import re
import subprocess
import sys
import tempfile
import threading
import time

HERE = Path(__file__).resolve().parent
CACHE_DIR = HERE / ".cache" / "v5_astra_batches"

MODEL_NAME = "gpt-6.2-astra"
BATCH_SIZE = 15
DEFAULT_WORKERS = 6

# 严厉禁止的“互联网大厂黑话 / 周报词 / 模板标头”
BANNED_WORDS = (
    "颗粒度", "口径", "对齐", "链路", "抓手", "两个维度", "多个维度",
    "缓冲窗口", "承接窗口", "赋能", "闭环", "底层逻辑", "顶层设计",
    "收口", "拉齐", "落地性", "边际收益", "【", "】", "```", "<think>", "</think>",
    "防御性龙语", "太极宗师", "标准 GPT 腔",
)

FLAVOR_DESC = {
    "nested_hedge": (
        "【嵌套逻辑叠甲与假否定流】最原汁原味的 ChatGPT 防御论证腔：先界定讨论前提与适用边界，"
        "再用「值得指出的是，这里的 X 并不代表 Y，也不意味着 Z」「单次观察不足以建立因果关系」"
        "「当然，并没有充足证据表明……」「我无意否认……但承认 A 与认为 B 原则上是两回事」等层层套娃把原意严密包裹，"
        "一本正经到滴水不漏、谁也挑不出逻辑漏洞，读起来令人哭笑不得。"
    ),
    "empathy_water": (
        "【温柔共情与情绪按摩流】经典 ChatGPT 心理咨询师/温柔爹味腔：先真诚接住情绪（如「你会有这种感受完全可以理解」"
        "「面对这种情况产生犹豫本来就很正常」），接着把话题拉向温和辩证（「没有非黑即白的标准答案」「往往取决于多重现实因素」），"
        "礼貌地从两面轻柔劝慰后，再把原话的核心事实和态度温柔但坚定地包进去，最后留出审慎权衡或温和祝福的余味。"
    ),
    "cautious_acad": (
        "【审慎免责与严谨限定流】经典 ChatGPT 专业免责腔：预先限定信息范围与客观前提（贴合当前场景：医疗/财务/法律/技术/日常，切勿串用），"
        "强调个体差异、潜在变量与不能替代专业判断，再严谨、克制地把原话中的所有数字、时间、条件、否定和风险逐一交代清楚，"
        "语气客观克制、滴水不漏。"
    ),
    "polite_dodge": (
        "【高情商礼貌婉拒与体面台阶流】可直接发给对方的极度礼貌版 GPT 消息：真诚感谢、充分共情、给足对方台阶，"
        "把拒绝/催促/划清边界包裹在无懈可击的体面措辞里，全程温柔客气但底线寸步不让，原话里的具体期限、数字和拒绝结论一丝不差。"
    ),
    "grand_trivial": (
        "【小事严肃学术化展开流】把一句生活大白话/短吐槽用极其郑重、克制、客观、层层界定的 ChatGPT 长文认真论述，"
        "比如从主观感受阈值、个体偏好差异、单次体验样本的局限性、多变量交织等角度一本正经铺开，最后庄重落回原话的直白吐槽，"
        "形成强烈而自然的荒诞喜剧反差。"
    ),
}

STYLE_HINT = {
    "plain": "标准 GPT 腔（先共情或界定前提，再自然引出原意，收尾温和）",
    "sharp": "满级太极端水流（先分别照顾两边立场、层层辩证找补，再委婉落回原话判断）",
    "tldr": "高情商礼貌沟通体（写成可以直接发给对方的得体消息，体面交代请求、边界或期限）",
}

AGGR_RANGE = {
    "gentle": (55, 145, "轻微润色（约 70～115 字），只加一层自然缓冲和收尾"),
    "standard": (105, 290, "标准叠甲（约 140～230 字），有铺垫、界定/辩证、核心事实和收尾"),
    "ruthless": (165, 390, "满级叠甲（约 210～320 字），多层前提界定、嵌套让步、反证边界与礼貌收尾"),
}

# 用于分配 groupB_v3 原本没有 flavor 的 250 条种子
SCENE_FLAVORS = {
    "general": ["nested_hedge", "grand_trivial", "empathy_water"],
    "workplace": ["polite_dodge", "empathy_water", "nested_hedge", "cautious_acad"],
    "refusal": ["polite_dodge", "cautious_acad", "empathy_water", "nested_hedge"],
    "finance": ["cautious_acad", "nested_hedge", "empathy_water"],
    "medical": ["cautious_acad", "empathy_water", "nested_hedge"],
    "legal": ["cautious_acad", "nested_hedge", "polite_dodge"],
}

NUM_RE = re.compile(r"\d+(?:\.\d+)?(?::\d{2})?%?")
HALLUCINATION_NOUNS = ("孩子", "宝宝", "家长", "老人", "配偶", "丈夫", "妻子", "医生")


def extract_numbers(text):
    return set(NUM_RE.findall(text))


def validate_dragon(item, dragon):
    if not isinstance(dragon, str):
        return "非字符串"
    text = dragon.strip()
    if not text:
        return "内容为空"
    for w in BANNED_WORDS:
        if w in text:
            return f"命中禁词:{w}"
    # 不允许 Markdown 标题或数字序号列表
    if re.search(r"(^|\n)\s*(?:#+ |[-*•] |\d+[.、）)])", text):
        return "包含列表或Markdown标题"
    lo, hi, _ = AGGR_RANGE.get(item["aggressiveness"], AGGR_RANGE["standard"])
    char_len = len(re.sub(r"\s+", "", text))
    if char_len < lo:
        return f"过短({char_len}<{lo})"
    if char_len > hi:
        return f"过长({char_len}>{hi})"
    # 关键数字保留检查（允许中文数字变体，仅检查阿拉伯数字 >= 2 位或含小数/冒号/%）
    plain = item["plain"]
    for num in extract_numbers(plain):
        if len(num) >= 2 or ":" in num or "%" in num or "." in num:
            if num not in text:
                # 兼容 39.5 <-> 39度半, 10:30 <-> 10点半 等合理中文时间表达
                if ":" in num:
                    h, m = num.split(":", 1)
                    if h in text and (m in text or (m == "30" and "半" in text)):
                        continue
                return f"丢失关键数字:{num}"
    # 禁止无中生有脑补常见无关人物（如原话没提“孩子”却写“给发烧的孩子”）
    for noun in ("孩子", "宝宝"):
        if noun not in plain and noun in text:
            return f"无中生有脑补:{noun}"
    return None


def build_batch_prompt(items, retry_hints=None):
    lines = [
        "你现在是顶级的中文语料编写专家，请帮我把下面的一组大白话（plain）逐条改写为【极其逼真、自然、令人会心一笑的真实 ChatGPT（GPT-5/6）防御性龙语】。",
        "",
        "【核心要求——务必逐条严格遵守】",
        "1. 极其自然地道：要像真的 ChatGPT 在聊天窗里认真回复人类那样，流畅、礼貌、审慎、一本正经、让人又气又想笑。每条的开头句式和行文节奏必须彼此错开，绝对不要每条都用相同的开头（不要批量用“这是一个很好的问题”或“就一般情况而言”开头）。",
        "2. 彻底禁止互联网大厂黑话与模板标签：严禁出现以下任何词语或符号："
        + "、".join(BANNED_WORDS) + "。严禁使用 Markdown 标题、分点序号（1. 2. -）、小标题或注释。",
        "3. 事实 100% 保真且绝不胡乱脑补：原话里的所有核心意思、人物、数字、时间、金额、百分比、否定（别/不要/不能/没）和条件必须完整保留（阿拉伯数字如 15%、39.5、18:00、200 尽量原样保留）。原话没提到“孩子/宝宝”等主体时绝对不要自己脑补！",
        "4. 人称与立场一致：原话是第一人称“我”表达想法或拒绝，译文也保持第一人称；原话是提醒/劝告“你”，译文也对对方说。场景免责不串台（聊日常吐槽时不要瞎套医疗/法律免责）。",
        "5. 严格按每条指定的【流派】【风格】【强度字数】来写，写成 1～2 段连贯的纯中文自然段落。",
        "",
        "【各流派写法说明】",
    ]
    used_flavors = sorted({it["flavor"] for it in items})
    for fl in used_flavors:
        lines.append(f"- {fl}: {FLAVOR_DESC[fl]}")

    lines.extend([
        "",
        "【输出格式】",
        '只输出一个合法的 JSON 对象，不要有任何解释前言或 Markdown 代码块围栏，格式严格为：',
        '{"items": [{"id": "原id", "dragon": "纯文本龙语译文"}, ...]}',
        "",
        "【待改写列表】",
    ])
    for it in items:
        _, _, len_desc = AGGR_RANGE.get(it["aggressiveness"], AGGR_RANGE["standard"])
        hint = f" | 【上次不合格需修正：{retry_hints[it['id']]}】" if retry_hints and it["id"] in retry_hints else ""
        lines.append(
            f"- id={it['id']} | scene={it['scene']} | style={STYLE_HINT[it['style']]} | "
            f"flavor={it['flavor']} | 强度={len_desc}{hint}\n  plain: {it['plain']}"
        )
    return "\n".join(lines)


def parse_json_response(raw_text):
    text = raw_text.strip()
    fence = re.search(r"```(?:json)?\s*\n(.*?)\n```", text, re.S | re.I)
    if fence:
        text = fence.group(1).strip()
    start = text.find("{")
    end = text.rfind("}")
    if start >= 0 and end > start:
        text = text[start:end + 1]
    data = json.loads(text)
    if isinstance(data, dict) and isinstance(data.get("items"), list):
        return {str(row["id"]): str(row["dragon"]).strip() for row in data["items"] if "id" in row and "dragon" in row}
    raise ValueError("JSON 结构缺少 items 列表")


def call_codex_astra(prompt_text, timeout_sec=180):
    with tempfile.NamedTemporaryFile("w+", suffix=".txt", delete=False, encoding="utf-8") as tf:
        out_path = Path(tf.name)
    try:
        cmd = [
            "codex.cmd", "exec",
            "-m", MODEL_NAME,
            "-c", 'model_reasoning_effort="low"',
            "--skip-git-repo-check",
            "--sandbox", "read-only",
            "-o", str(out_path),
            "-",
        ]
        proc = subprocess.run(
            cmd,
            input=prompt_text,
            capture_output=True,
            encoding="utf-8",
            errors="replace",
            timeout=timeout_sec,
        )
        content = out_path.read_text(encoding="utf-8", errors="replace").strip() if out_path.exists() else ""
        if not content:
            content = proc.stdout.strip()
        if proc.returncode != 0 and not content:
            raise RuntimeError(f"codex rc={proc.returncode}: {proc.stderr[-300:]}")
        return content
    finally:
        out_path.unlink(missing_ok=True)


def process_batch(batch_id, items, force=False):
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    cache_file = CACHE_DIR / f"batch_{batch_id:03d}.json"
    results = {}
    if cache_file.is_file() and not force:
        try:
            cached = json.loads(cache_file.read_text(encoding="utf-8"))
            for it in items:
                val = cached.get(it["id"])
                if val and validate_dragon(it, val) is None:
                    results[it["id"]] = val
        except Exception:
            results = {}

    if len(results) == len(items):
        return batch_id, results, "cached"

    retry_hints = {}
    for attempt in range(1, 5):
        missing = [it for it in items if it["id"] not in results]
        if not missing:
            break
        prompt = build_batch_prompt(missing, retry_hints=retry_hints)
        try:
            raw = call_codex_astra(prompt)
            parsed = parse_json_response(raw)
        except Exception as exc:
            print(f"[batch {batch_id:03d}] attempt {attempt} error: {exc}", flush=True)
            time.sleep(2)
            continue

        # 检查批内开头 10 字重复
        seen_openings = {v[:10] for v in results.values()}
        for it in missing:
            cand = parsed.get(it["id"])
            if not cand:
                retry_hints[it["id"]] = "未返回该条目，请务必补齐"
                continue
            err = validate_dragon(it, cand)
            if err:
                retry_hints[it["id"]] = err
                continue
            op = cand[:10]
            if op in seen_openings and attempt < 4:
                retry_hints[it["id"]] = f"开头「{op}」与同批重复，请换一个全新开头"
                continue
            seen_openings.add(op)
            results[it["id"]] = cand
            retry_hints.pop(it["id"], None)

        cache_file.write_text(json.dumps(results, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    still_missing = [it["id"] for it in items if it["id"] not in results]
    status = "ok" if not still_missing else f"partial(missing={len(still_missing)}:{still_missing[:5]})"
    return batch_id, results, status


def load_all_tasks():
    b_raw = json.loads((HERE / "v3_gpt_heavy_dragon.json").read_text(encoding="utf-8"))["groupB_v3"]
    d_raw = json.loads((HERE / "v5_seeds_d.json").read_text(encoding="utf-8"))["seeds"]

    tasks = []
    for idx, x in enumerate(b_raw):
        scene = x["scene"]
        flavors = SCENE_FLAVORS.get(scene, ["nested_hedge", "empathy_water"])
        # 职场和拒绝风格为 tldr 时多给 polite_dodge
        if x["style"] == "tldr" and scene in ("workplace", "refusal"):
            flavor = "polite_dodge" if idx % 3 != 0 else flavors[idx % len(flavors)]
        elif len(x["plain"]) <= 16 and scene == "general":
            flavor = "grand_trivial" if idx % 2 == 0 else "nested_hedge"
        else:
            flavor = flavors[idx % len(flavors)]
        tasks.append({
            "id": x["id"],
            "group": "groupB_v5",
            "scene": scene,
            "style": x["style"],
            "aggressiveness": x.get("aggressiveness", "standard"),
            "flavor": flavor,
            "plain": x["plain"].strip(),
        })

    for x in d_raw:
        tasks.append({
            "id": x["id"],
            "group": "groupD_v5",
            "scene": x["scene"],
            "style": x["style"],
            "aggressiveness": x["aggressiveness"],
            "flavor": x["flavor"],
            "plain": x["plain"].strip(),
        })
    return tasks


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--workers", type=int, default=DEFAULT_WORKERS)
    parser.add_argument("--batch-size", type=int, default=BATCH_SIZE)
    parser.add_argument("--limit-batches", type=int, default=0, help="仅跑前 N 批用于抽检，0 表示全跑")
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()

    tasks = load_all_tasks()
    batches = [tasks[i:i + args.batch_size] for i in range(0, len(tasks), args.batch_size)]
    if args.limit_batches > 0:
        batches = batches[:args.limit_batches]

    print(f"Total tasks={len(tasks)}, running {len(batches)} batches with {args.workers} workers via {MODEL_NAME}", flush=True)
    t0 = time.monotonic()
    all_results = {}
    lock = threading.Lock()
    done_cnt = 0

    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        futs = {pool.submit(process_batch, idx + 1, batch, args.force): idx + 1 for idx, batch in enumerate(batches)}
        for fut in as_completed(futs):
            bid, res, status = fut.result()
            with lock:
                all_results.update(res)
                done_cnt += 1
                elapsed = time.monotonic() - t0
                print(f"[{done_cnt:02d}/{len(batches):02d}] batch {bid:03d} -> {status} ({len(res)} items, {elapsed:.1f}s)", flush=True)

    if args.limit_batches > 0:
        # 抽检模式打印前 5 条样张
        print("\n=== SAMPLE OUTPUTS ===")
        for it in batches[0][:5]:
            print(f"\n[{it['id']}] ({it['scene']}/{it['style']}/{it['aggressiveness']}/{it['flavor']})")
            print(f"PLAIN : {it['plain']}")
            print(f"DRAGON: {all_results.get(it['id'], '<MISSING>')}")
        return

    # 汇总写出 v5_astra_dragon.json
    group_b_out = []
    group_d_out = []
    missing_ids = []
    for it in tasks:
        dragon = all_results.get(it["id"])
        if not dragon:
            missing_ids.append(it["id"])
            continue
        rec = {
            "id": it["id"],
            "scene": it["scene"],
            "style": it["style"],
            "aggressiveness": it["aggressiveness"],
            "flavor": it["flavor"],
            "plain": it["plain"],
            "dragon": dragon,
        }
        if it["group"] == "groupB_v5":
            group_b_out.append(rec)
        else:
            group_d_out.append(rec)

    out_path = HERE / "v5_astra_dragon.json"
    out_path.write_text(
        json.dumps(
            {
                "generator": MODEL_NAME,
                "groupB_v5": group_b_out,
                "groupD_v5": group_d_out,
                "missing": missing_ids,
            },
            ensure_ascii=False,
            indent=2,
        ) + "\n",
        encoding="utf-8",
    )
    print(f"\nDONE! Saved {len(group_b_out)} groupB_v5 + {len(group_d_out)} groupD_v5 (missing={len(missing_ids)}) -> {out_path}", flush=True)


if __name__ == "__main__":
    main()
