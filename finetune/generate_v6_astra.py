"""调用本机 codex (gpt-6.2-astra) 8 线程并发生成 v6 封神级纯正 GPT-6 龙语强化语料。

核心升级：
1. 全面拔高 GPT-6「概念限定 + 假否定边界 + 因果/样本局限免责 + 端水不松口」纯正龙语浓度；
2. 严打无中生有脑补（医疗/法律题严禁自动脑补“孩子/宝宝/老人/孕妇”或原文未提的急救操作步骤）；
3. 严打“吐槽误写成给对方发信”（vent 模式严禁出现“客服您好/老板您好/麻烦您”等发信称呼）；
4. 硬卡字数下限：standard >= 155 字，ruthless >= 235 字，彻底消灭 80 字偏短普通真人感。
"""

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import json
from pathlib import Path
import re
import subprocess
import tempfile
import threading
import time

HERE = Path(__file__).resolve().parent
CACHE_DIR = HERE / ".cache" / "v6_astra_batches"

MODEL_NAME = "gpt-6.2-astra"
BATCH_SIZE = 12
DEFAULT_WORKERS = 8

# 彻底封杀互联网大厂黑话、模板标头和思考标签
BANNED_WORDS = (
    "颗粒度", "口径", "对齐", "链路", "抓手", "两个维度", "多个维度",
    "缓冲窗口", "承接窗口", "赋能", "闭环", "底层逻辑", "顶层设计",
    "收口", "拉齐", "落地性", "边际收益", "【", "】", "```", "<think>", "</think>",
    "防御性龙语", "太极宗师", "标准 GPT 腔",
)

# 原文未提及时严禁脑补的额外人物身份与急救步骤词
HALLUCINATION_FORBIDDEN = (
    "孩子", "宝宝", "小孩", "儿童", "婴儿", "老人", "孕妇", "家长",
    "侧卧", "呼吸道", "塞东西", "强行按住", "人工呼吸", "心肺复苏", "催吐",
)

# 当 roleMode == "vent"（本人吐槽/感叹）时严禁出现对当事人的发信称呼
VENT_FORBIDDEN = (
    "客服您好", "老板您好", "经理您好", "领导您好", "老师您好", "医生您好",
    "麻烦您直接", "感谢您的理解", "请您核实", "期待您的回复",
)

AGGR_RANGE = {
    "standard": (155, 295, "标准高浓度 GPT-6 叠甲（目标 180～245 字）：概念界定 + 假否定/前提铺垫 + 原文核心事实与态度 + 审慎收尾"),
    "ruthless": (235, 420, "满级封神 GPT-6 套娃叠甲（目标 270～355 字）：多层概念限定、反复假否定边界、单次样本/因果免责、承认变量却毫不动摇落回原判"),
}

FLAVOR_DESC = {
    "nested_hedge": (
        "【封神级 GPT-6 嵌套概念界定 + 假否定流】最正宗、最让人笑出声的 ChatGPT 6 防御套娃腔："
        "先把原话里的核心词或判断框定在极窄的主观/单次范围内（如「这里的 X 仅指……并不代表……也不意味着……」），"
        "再一本正经声明样本局限或拒绝外推（「单次体验不足以建立因果关系」「我并没有充足证据表明……」「我无意否认……但承认 A 与认为 B 原则上是两回事」），"
        "最后把原话的直白吐槽/硬结论原封不动稳稳落回，逻辑滴水不漏到荒诞好笑。"
    ),
    "grand_trivial": (
        "【生活小事严肃学术化展开流】把一句极短的大白话/日常吐槽当成一篇极其郑重、严谨、克制的 ChatGPT 辩证长文来写："
        "认真剖析主观感受阈值、个体偏好差异、单次样本的有限性、预期与实际体验的偏差，层层限定后再极其认真地落回原话的直白结论，形成强烈的喜剧反差。"
    ),
    "cautious_acad": (
        "【严谨审慎限定流（零脑补铁律）】经典 ChatGPT 专业审慎腔：先限定适用范围、个体差异与不可替代专业评估的边界，"
        "再严谨、克制地把原话里的每一个数字、时间、剂量、禁忌与风险原样展开强调。严禁无中生有添加原文没提的人物（如孩子/老人）或额外操作建议！"
    ),
    "polite_dodge": (
        "【高情商滴水不漏发信体（仅限 message 模式）】礼貌、克制、给足对方台阶、体面得像真 GPT 帮你润色好的直接可发消息，"
        "兼顾对方立场与理解，但对时间节点、缺漏项和底线拒绝一步不让，且绝不夹带大厂黑话。"
    ),
}

STYLE_HINT = {
    "plain": "标准 GPT 腔（概念限定/先共情铺垫，再自然引出原意，审慎收尾）",
    "sharp": "满级太极端水流（两边兼顾、反复找补与反证限定，再委婉而坚决地落回原判）",
    "tldr": "职场高情商沟通体（可直接发给对方的体面消息，礼貌清晰交代边界与截止时间）",
}

NUM_RE = re.compile(r"\d+(?:\.\d+)?(?::\d{2})?%?")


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
    if re.search(r"(^|\n)\s*(?:#+ |[-*•] |\d+[.、）)])", text):
        return "包含列表或Markdown标题"
    lo, hi, _ = AGGR_RANGE[item["aggressiveness"]]
    char_len = len(re.sub(r"\s+", "", text))
    if char_len < lo:
        return f"过短({char_len}<{lo}，请按目标字数充分展开GPT-6概念限定与假否定叠甲)"
    if char_len > hi:
        return f"过长({char_len}>{hi})"

    plain = item["plain"]
    # 关键数字检查
    for num in extract_numbers(plain):
        if len(num) >= 2 or ":" in num or "%" in num or "." in num:
            if num not in text:
                if ":" in num:
                    h, m = num.split(":", 1)
                    if h in text and (m in text or (m == "30" and "半" in text)):
                        continue
                return f"丢失关键数字:{num}"

    # 严苛零脑补检查
    for word in HALLUCINATION_FORBIDDEN:
        if word not in plain and word in text:
            return f"严禁无中生有脑补:{word}"

    # 严苛吐槽/发信边界检查
    if item["roleMode"] == "vent":
        for phrase in VENT_FORBIDDEN:
            if phrase in text:
                return f"吐槽模式禁止写成发信称呼:{phrase}"
        if text.startswith(("您好", "客服", "老板您好", "经理您好")):
            return "吐槽模式禁止用发信抬头开头，请保持第一人称向旁人吐槽/表态"
    return None


def build_batch_prompt(items, retry_hints=None):
    lines = [
        "你是全球最懂 ChatGPT（尤其是 GPT-5 / GPT-6）防御性叠甲文风的中文语料大师。",
        "请把下面这组大白话（plain）逐条改写为【极致还原、浓度拉满、零大厂黑话、令人拍案叫绝的真实 GPT 防御性龙语】。",
        "",
        "【标杆范本参考（只学神韵与结构节奏，绝对禁止照抄具体句子）】",
        "范本1（原话：我今天彻底不想上班了，但也没打算立刻辞职。）→",
        "「先把我今天的感受和我准备采取的动作分开理解，可能比较不容易把一句牢骚读成一份人事通知。单就今天而言，我已经彻底不想上班了。此处的彻底限定的是今天这份不想的程度，不代表我对工作里的每一件事都持同等程度的否定，也不意味着昨天和明天理应接受同一份判断。至于造成这种状态的原因，我并没有足够证据把它归给某一次会议或某一项任务，正如归因暂时做不出来，也不能反过来证明我的感受其实没有那么强烈。对应到行动层面，我并没打算立刻辞职，这仅说明眼下没有执行这一步的计划，既不构成长期留任的承诺，也不要求我为了显得前后一致，就把今天的彻底改口成稍微有点。」",
        "",
        "范本2（原话：这只猫看起来很黏人，其实只是饿了想讨罐头。）→",
        "「就一般情况而言，一只猫主动贴近人，确实容易给人留下很黏人的印象。值得指出的是，我承认这只猫看起来很黏人，并不代表我已经确认它有持续寻求陪伴的倾向，也不意味着暂时缺乏这种确认，就足以否定它在别的时候可能确实想跟人待在一起。这里所说的黏人，仅指我对眼前行为的主观描述，尚不足以据此建立亲密程度与贴近频率之间的因果关系。不过，倘若把讨论范围收回到它眼下为什么凑过来，这回其实只是饿了，想讨个罐头。这个判断也仅限于本次讨罐头，不能反过来作为它每次靠近都有同一诉求的证据，至于它平时究竟黏不黏人，可以等罐头吃完再议。」",
        "",
        "【铁律（违反任意一条将被打回重写）】",
        "1. 浓度必须拉满、开头句式绝不雷同：每条都必须像真 GPT-6 附体（概念边界限定、假否定找补、单次样本局限、承认变量但不动摇原判断），不要写成普通真人三言两语！本批所有条目的开头前 8 个字必须完全不同。",
        "2. 零大厂黑话、零列表：严禁出现以下任何词或符号：" + "、".join(BANNED_WORDS) + "。严禁 Markdown 标题、序号列表（1. 2. -）。写成 1～2 段流畅纯中文。",
        "3. 绝对零脑补（尤其医疗/法务/财务）：原话里的所有数字、时间、百分比、剂量、否定与条件必须 100% 保留。原话没提“孩子/宝宝/小孩/儿童/老人/孕妇/家长”时绝对严禁自己脑补！原话没提“侧卧/呼吸道/塞东西/强行按住/催吐”等额外急救步骤时绝对严禁自行扩充科普！只围绕原文已有事实做审慎限定与叠甲。",
        "4. 严格遵守 roleMode 立场：",
        "   - roleMode=vent：这是说话人对朋友或自言自语的吐槽/感叹！即使原文提到“客服/商家/老板/物业/HR”，也必须保持第三人称谈论对方，绝对禁止写成「客服您好」「老板您好」「麻烦您核实」这类直接写给对方的投诉信或邮件！",
        "   - roleMode=advise：对“你”或泛指读者的审慎提醒，严禁编造具体患者身份或额外步骤。",
        "   - roleMode=message：直接发给对方的得体职场消息，礼貌清晰但底线坚决。",
        "5. 字数必须达标：standard 档务必写满 175～245 字，ruthless 档务必写满 265～355 字！",
        "",
        "【本批用到的流派】",
    ]
    for fl in sorted({it["flavor"] for it in items}):
        lines.append(f"- {fl}: {FLAVOR_DESC[fl]}")

    lines.extend([
        "",
        "【输出格式】",
        '只输出一个合法 JSON 对象，不要有任何前言或代码块围栏：{"items": [{"id": "原id", "dragon": "纯文本龙语译文"}, ...]}',
        "",
        "【待改写列表】",
    ])
    for it in items:
        _, _, len_desc = AGGR_RANGE[it["aggressiveness"]]
        hint = f" | 【上次不合格需修正：{retry_hints[it['id']]}】" if retry_hints and it["id"] in retry_hints else ""
        lines.append(
            f"- id={it['id']} | scene={it['scene']} | roleMode={it['roleMode']} | style={STYLE_HINT[it['style']]} | "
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

        seen_openings = {v[:8] for v in results.values()}
        for it in missing:
            cand = parsed.get(it["id"])
            if not cand:
                retry_hints[it["id"]] = "未返回该条目，请务必补齐"
                continue
            err = validate_dragon(it, cand)
            if err:
                retry_hints[it["id"]] = err
                continue
            op = cand[:8]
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


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--workers", type=int, default=DEFAULT_WORKERS)
    parser.add_argument("--batch-size", type=int, default=BATCH_SIZE)
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()

    tasks = json.loads((HERE / "v6_seeds_elite.json").read_text(encoding="utf-8"))["seeds"]
    batches = [tasks[i:i + args.batch_size] for i in range(0, len(tasks), args.batch_size)]
    print(f"Total v6 elite tasks={len(tasks)}, {len(batches)} batches, {args.workers} workers via {MODEL_NAME}", flush=True)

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

    out_rows = []
    missing_ids = []
    for it in tasks:
        dragon = all_results.get(it["id"])
        if not dragon:
            missing_ids.append(it["id"])
            continue
        out_rows.append({**it, "dragon": dragon})

    out_path = HERE / "v6_astra_elite.json"
    out_path.write_text(
        json.dumps({"generator": MODEL_NAME, "groupE_v6": out_rows, "missing": missing_ids}, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    avg_std = [len(re.sub(r"\s+", "", r["dragon"])) for r in out_rows if r["aggressiveness"] == "standard"]
    avg_ruth = [len(re.sub(r"\s+", "", r["dragon"])) for r in out_rows if r["aggressiveness"] == "ruthless"]
    print(
        f"\nDONE! Saved {len(out_rows)} groupE_v6 (missing={len(missing_ids)}) -> {out_path}\n"
        f"Avg standard={sum(avg_std)/max(1,len(avg_std)):.1f} chars ({len(avg_std)} rows), "
        f"Avg ruthless={sum(avg_ruth)/max(1,len(avg_ruth)):.1f} chars ({len(avg_ruth)} rows)",
        flush=True,
    )


if __name__ == "__main__":
    main()
