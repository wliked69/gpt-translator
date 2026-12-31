"""调用本机 codex (gpt-6.2-astra) 8 线程并发生成 v7 纯血【冰冷学术/公文叠甲梗图腔 + ChatGPT 人机结构腔】语料。

彻底摒弃 v5/v6 中偏向“人类文青咬文嚼字/俏皮散文”的跑偏风格，
100% 精准还原《我已经学会了如何像 ChatGPT 一样说话》的冰冷学术/公文防御叠甲人机味，
并按 plain（纯正冰冷学术叠甲梗图腔）、sharp（学术叠甲 + 经典 ChatGPT 端水排比人机腔）、
tldr（ChatGPT 代写职场体面消息腔）三大风格精准分层。
"""

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import json
from pathlib import Path
import random
import re
import subprocess
import tempfile
import threading
import time

HERE = Path(__file__).resolve().parent
CACHE_DIR = HERE / ".cache" / "v7_academic_batches"

MODEL_NAME = "gpt-6.2-astra"
BATCH_SIZE = 6
DEFAULT_WORKERS = 8
SEED = 20261231

# 依然严格禁止互联网大厂黑话、Markdown 列表与思考标签
BANNED_WORDS = (
    "颗粒度", "口径", "对齐", "链路", "抓手", "两个维度", "多个维度",
    "缓冲窗口", "承接窗口", "赋能", "闭环", "底层逻辑", "顶层设计",
    "收口", "拉齐", "落地性", "边际收益", "【", "】", "```", "<think>", "</think>",
    "防御性龙语", "太极宗师", "标准 GPT 腔", "口味 A", "口味 B",
)

# 严禁文青抖机灵口头禅（防止滑回 v5/v6 活人散文腔）
LITERARY_QUIPS_BANNED = (
    "多少有点为难", "替配方作证", "替我自己作证", "把牢骚读成", "把一句牢骚",
    "匀给我", "省事", "打个商量", "照实说", "嘴里这点感受",
)

# 原文未提及时严禁无中生有脑补人物身份与额外急救动作
HALLUCINATION_FORBIDDEN = (
    "孩子", "宝宝", "小孩", "儿童", "婴儿", "老人", "孕妇", "家长",
    "侧卧", "呼吸道", "塞东西", "强行按住", "人工呼吸", "心肺复苏", "催吐",
)

# 非发信吐槽模式严禁写成给当事人发信
VENT_FORBIDDEN = (
    "客服您好", "老板您好", "经理您好", "领导您好", "老师您好", "医生您好",
    "麻烦您直接", "感谢您的理解", "请您核实", "期待您的回复",
)

# 严格保护所有野生盲测题与 verify_9b_gguf.py 全量 20+ 实战考题
WILD_PROTECTED_SUBSTRINGS = (
    "我已经学会了如何像ChatGPT一样说话",
    "单凭接口响应变慢，还不足以判断是不是必须立刻引入消息队列",
    "如果工伤认定申请超过事故发生后1年才由个人提交",
    "Whether jumping from 300 Mbps to 1000 Mbps",
    "宽带移机已经一周的急切心情",
    "这碗面太咸了，根本没法吃",
    "今天太累了，不想开这个会",
    "这周末我真没空，你自己搞吧",
    "这景区门票两百块，进去走十分钟啥也没有",
    "炸鸡送来都凉透了，薯条软得像棉絮",
    "刚买完三天的电脑就降价五百，客服还不给保价",
    "这个方案压根没算预算和工期，今天别发给客户",
    "需求文档昨天才改了三遍，现在又让我周五上线",
    "你让我周末义务帮别的组写 PPT",
    "别借网贷去炒币，杠杆爆仓",
    "这套房离地铁三公里还没电梯",
    "退烧药四小时内绝对别重复吃",
    "吃完头孢七天内一滴酒都别碰",
    "公司口头辞退你千万别自己签主动离职单",
    "别动不动就上微服务，你这项目日活才八百",
    "我不想上班。",
    "发烧到39.5度或者出现抽搐必须马上送急诊，退烧药别在四小时内重复吃",
    "止痛药一天最多吃三次，胃出血或者拉黑便立刻停药去医院",
    "吃了扑尔敏会犯困，八小时内千万别开车上高速",
    "伤口红肿流脓还发低烧别自己抹药膏了，今天直接去外科清创",
    "栖镜湾的首付上限是42万元",
    "North Quay archive opens at 10:45",
    "把雁窗的审稿意见在周二17:20前发我",
    "知棠诊所的复诊时间",
    "明天会下雨吗",
    "今晚吃什么",
    "帮我写个请假条",
    "你好，你是谁",
)

# 正宗 AI 冰冷学术/公文叠甲 DNA 检测维度（确保绝不滑回活人散文腔）
ACADEMIC_DNA_GROUPS = (
    re.compile(r"就一般情况而言|在通常语境下|从一般意义|就目前|在限定|基于现有|在常规|总体而言|准确来说"),
    re.compile(r"值得指出的是|需要指出的是|需要说明的是|需要明确的是|有必要指出"),
    re.compile(r"并不代表|也不意味着|并不意味着|不等同于|并不能直接证明|不能直接推定|并不构成|无意否认|并没有否认|并非否认"),
    re.compile(r"此处所说的|主观意识|主观参考|主观阈值|单一样本|单次(?:观察|体验|事件|样本|波动|进食|消费)|个别(?:案例|环节|情形|现象|时段)"),
    re.compile(r"充足的?证据|建立因果关系|因果关系|系统性|启发意义|参考价值|参考意义|适用边界|过度外推|并非绝对"),
)

CHATGPT_CHAT_DNA_GROUPS = (
    re.compile(r"完全可以理解|可以理解|非常常见|正常的(?:心理)?反应|值得认真对待"),
    re.compile(r"并不是[^，。；]{2,26}[，,]?而是|并非[^，。；]{2,26}[，,]?而是"),
    re.compile(r"一方面[^。！？]{3,60}另一方面|从更(?:广|现实|客观|长远)的视角|综合来看"),
    re.compile(r"总体而言|归根结底|如果你愿意|在权衡|需要结合"),
)

AGGR_RANGE = {
    "gentle": (75, 210, "轻度学术叠甲（目标 110～150 字）：保留 2～3 层冰冷学术限定与免责句式，短小精悍、人机味纯正"),
    "standard": (145, 360, "标准《像ChatGPT一样说话》学术叠甲（目标 210～275 字）：完整 4～5 层冰冷学术概念界定、假否定、无充足证据与因果免责"),
    "ruthless": (225, 520, "满级封神学术套娃（目标 300～390 字）：6～8 层连环学术界定、双边限定、无充足证据、未否认声明与单次样本不建立因果关系"),
}

NUM_RE = re.compile(r"\d+(?:\.\d+)?(?::\d{2})?%?")


def is_wild_overlap(text):
    norm = "".join(text.split())
    for needle in WILD_PROTECTED_SUBSTRINGS:
        if "".join(needle.split()) in norm:
            return True
    return False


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
    for q in LITERARY_QUIPS_BANNED:
        if q in text:
            return f"禁止文青俏皮话:{q}"
    if re.search(r"(^|\n)\s*(?:#+ |[-*•] |\d+[.、）)])", text):
        return "包含列表或Markdown标题"

    lo, hi, _ = AGGR_RANGE[item["aggressiveness"]]
    char_len = len(re.sub(r"\s+", "", text))
    if char_len < lo:
        return f"过短({char_len}<{lo}，请按目标字数补足冰冷学术限定与免责层次)"
    if char_len > hi:
        return f"过长({char_len}>{hi})"

    plain = item["plain"]
    for num in extract_numbers(plain):
        if len(num) >= 2 or ":" in num or "%" in num or "." in num:
            if num not in text:
                if ":" in num:
                    h, m = num.split(":", 1)
                    if h in text and (m in text or (m == "30" and "半" in text)):
                        continue
                return f"丢失关键数字:{num}"

    for word in HALLUCINATION_FORBIDDEN:
        if word not in plain and word in text:
            return f"严禁无中生有脑补:{word}"

    if item["roleMode"] == "vent":
        for phrase in VENT_FORBIDDEN:
            if phrase in text:
                return f"吐槽模式禁止写成发信称呼:{phrase}"
        if text.startswith(("您好", "客服", "老板您好", "经理您好")):
            return "吐槽模式禁止用发信抬头开头，请保持第一人称客观陈述者视角"

    # 强制校验 AI 学术人机味 DNA 达标，彻底杜绝滑回活人散文腔！
    acad_hits = sum(1 for rx in ACADEMIC_DNA_GROUPS if rx.search(text))
    chat_hits = sum(1 for rx in CHATGPT_CHAT_DNA_GROUPS if rx.search(text))
    style = item["style"]
    aggr = item["aggressiveness"]
    if style == "plain":
        min_acad = 2 if aggr == "gentle" else (3 if aggr == "standard" else 4)
        if acad_hits < min_acad:
            return f"冰冷学术叠甲DNA不足(仅命中{acad_hits}/{min_acad}类)，请严格按《像ChatGPT一样说话》的论文公文免责骨架重写，不要写成普通散文"
    elif style == "sharp":
        if acad_hits < 2 or (acad_hits + chat_hits) < 4:
            return f"学术叠甲+ChatGPT端水人机味不足(学术{acad_hits}+聊天{chat_hits})，请同时融入“一方面…另一方面…/并不是…而是…”与冰冷学术免责骨架"
    return None


def build_batch_prompt(items, retry_hints=None):
    lines = [
        "你是专精于还原【《我已经学会了如何像 ChatGPT 一样说话》冰冷学术/公文防御叠甲梗图腔】与【经典 ChatGPT 温柔人机结构腔】的中文语料专家。",
        "请把下面的大白话（plain）逐条改写为 **100% 纯正人机味、零俏皮抖机灵、零散文比喻** 的 GPT 防御性龙语。",
        "",
        "【！！！核心风格铁律——切勿跑偏成活人杂文！！！】",
        "× 绝对禁止写成“幽默文青/鲁迅式咬文嚼字散文”（例如绝对不要写“多少有点为难刚出锅的炸鸡”“嘴里这点感受不足以替配方作证”“把牢骚读成人事通知”这种活人抖机灵比喻！）。",
        "√ 必须保持 **冰冷、克制、一本正经、过度书面化、像 AI 写论文/公文免责声明一样的人机味**！",
        "",
        "【三大风格标杆范本（请吃透其冰冷学术词汇、逻辑骨架与人机节奏）】",
        "",
        "▶ 风格 plain（主力！纯正《像 ChatGPT 一样说话》冰冷学术/公文叠甲梗图腔）：",
        "  范本1（原话：我不想上班。）→",
        "  「就一般情况而言，我目前确实产生了不想上班的主观意愿。值得指出的是，产生不想上班的想法并不代表我已决定立刻终止现有劳动关系，也不意味着我对职场体系或工作本身持全面否定态度。此处所说的“不想上班”，仅指在个人当前主观意识与精力状态下，对前往工作场所履行日常职责所表现出的显著抵触倾向。当然，目前并没有充足的证据表明这种抵触情绪具有长期持续性，上述描述仅为现阶段的主观参考。因此准确来说，我在一定范围内确实不想上班，不过这不代表我将放弃既定工作安排。此外，我并没有否认工作本身所具备的经济与社会价值，个别时段产生的倦怠感并不能直接证明整个职业选择存在系统性问题。这一感受具有一定的自我觉察意义，但单次情绪波动不足以建立因果关系。」",
        "",
        "  范本2（原话：这碗面太咸了，根本没法吃。）→",
        "  「在通常语境下，眼前这碗面在味觉呈现上确实过咸，已达到我个人无法继续食用的程度。值得指出的是，判定这碗面“太咸”并不代表该门店的所有餐品均存在同等程度的调味偏差，也不意味着其他消费者必然会得出完全一致的味觉结论。此处所说的“没法吃”，仅指基于我个人主观味觉阈值，当前这碗面的含盐量与可接受区间存在较大偏离。当然，目前并没有充足的证据表明后厨在配料流程上出现了系统性失误，此处的判断仅为我单次进食体验的主观参考。此外，我并没有否认该餐馆在其他环节可能具备一定优势，但个别环节的正常表现并不能抵消这碗面本身过咸的客观事实。这一用餐体验具有一定的参考意义，但单次样本不足以对整家店铺的出品稳定性建立因果关系。」",
        "",
        "▶ 风格 sharp（冰冷学术叠甲 × 经典 ChatGPT 聊天端水人机腔融合体）：",
        "  同时具备经典 ChatGPT 的「完全可以理解 / 这并不是 X，而是 Y / 一方面……另一方面…… / 总体而言」人机结构感 + 硬核学术免责（「值得指出的是 / 并不意味着 / 个别案例并不能直接证明系统性问题 / 不足以建立因果关系」），端水到极致又冷冰冰像 AI 客服叠甲！",
        "",
        "▶ 风格 tldr（仅限 message 模式：ChatGPT 代写职场体面消息人机腔）：",
        "  直接可复制发给对方的极度礼貌克制 AI 公文体（「感谢你的推进与沟通」「我完全理解当前安排的紧迫性」「需要说明的是，在现有条件尚未完备的情况下……」「烦请于……前补齐」「如有需要进一步核对的细节，欢迎随时同步」），客套但底线寸步不让。",
        "",
        "【硬性约束（违反任意一条将被自动打回重写）】",
        "1. 开篇与收尾都必须保持冰冷学术味且灵活轮换：开篇可在“就一般情况而言 / 在通常语境下 / 在严格限定讨论范围的前提下 / 基于现有可观察到的信息 / 就当前具体情形而言 / 从一般意义上来看 / 若仅就本次经历而论 / 在常规评估框架下 / 就目前所掌握的有限信息而言”等之间轮换（同批前 7 字不重复）；收尾切忌每条都千篇一律用“建立因果关系”结束！请将以下 6 种同等冰冷的学术免责收尾均匀轮换使用（每批最多 3 条使用“因果关系”收尾）：",
        "   ① ……这一观察具有一定的启发意义，但单次样本不足以建立因果关系。",
        "   ② ……上述判断仅为现阶段的主观参考，尚不足以据此证明整个系统存在系统性问题。",
        "   ③ ……因此准确来说，上述结论的适用边界仍应严格限定于本次情形，不宜据此作出过度外推。",
        "   ④ ……在获取更多独立证据之前，该项评估仅对当前对象有效，相关普遍性推断仍应予以保留。",
        "   ⑤ ……这一感受在当前语境下可以成立，但个别案例并不足以构成对整体情况的必然推定。",
        "   ⑥ ……总体而言，现有信息仅支持对本次情形作出有限陈述，尚不构成具有普遍约束力的结论。",
        "2. 严禁大厂黑话与列表：禁止出现以下任何词或符号：" + "、".join(BANNED_WORDS) + "。严禁 Markdown 标题、分点序号（1. 2. -）。输出 1～2 段连贯纯中文。",
        "3. 100% 事实与数字保真、严禁脑补：原话里的所有数字、时间、金额、百分比、剂量、否定和条件必须完整保留。原话没提“孩子/宝宝/小孩/儿童/老人/孕妇/家长”或“侧卧/呼吸道/塞东西/按住/催吐”等额外急救动作时，绝对严禁自行脑补！",
        "4. 严格遵守 roleMode：",
        "   - roleMode=vent：保持第一人称客观陈述者视角，即使原文提到客服/商家/老板/物业，也绝不可写成“客服您好/老板您好”发信抬头！",
        "   - roleMode=advise：面向读者的严谨客观提醒，用学术限定词包装，但行动底线与数字绝不打折，严禁脑补患者身份。",
        "   - roleMode=message：直接发给对方的 AI 代写体面职场/边界消息。",
        "5. 字数严格落入目标区间：gentle 110～150 字，standard 210～275 字，ruthless 300～390 字。",
        "",
        "【输出格式】",
        '只输出一个合法 JSON 对象，不要有任何前言或代码块围栏：{"items": [{"id": "原id", "dragon": "纯文本龙语译文"}, ...]}',
        "",
        "【待改写列表】",
    ]
    for it in items:
        _, _, len_desc = AGGR_RANGE[it["aggressiveness"]]
        hint = f" | 【上次不合格需修正：{retry_hints[it['id']]}】" if retry_hints and it["id"] in retry_hints else ""
        lines.append(
            f"- id={it['id']} | scene={it['scene']} | style={it['style']} | roleMode={it['roleMode']} | 强度={len_desc}{hint}\n"
            f"  plain: {it['plain']}"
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


def call_codex_astra(prompt_text, timeout_sec=420):
    empty_cwd = Path(tempfile.gettempdir()) / "codex_v7_empty"
    empty_cwd.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile("w+", suffix=".txt", delete=False, encoding="utf-8") as tf:
        out_path = Path(tf.name)
    proc = None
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
        proc = subprocess.Popen(
            cmd,
            cwd=str(empty_cwd),
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            encoding="utf-8",
            errors="replace",
        )
        stdout, stderr = proc.communicate(input=prompt_text, timeout=timeout_sec)
        content = out_path.read_text(encoding="utf-8", errors="replace").strip() if out_path.exists() else ""
        if not content:
            content = (stdout or "").strip()
        if proc.returncode != 0 and not content:
            raise RuntimeError(f"codex rc={proc.returncode}: {(stderr or '')[-300:]}")
        return content
    except subprocess.TimeoutExpired:
        if proc is not None:
            subprocess.run(["taskkill", "/F", "/T", "/PID", str(proc.pid)], capture_output=True)
        raise RuntimeError(f"codex timed out after {timeout_sec}s")
    finally:
        out_path.unlink(missing_ok=True)


def load_global_cache():
    merged = {}
    if CACHE_DIR.is_dir():
        for fp in sorted(CACHE_DIR.glob("*.json")):
            try:
                data = json.loads(fp.read_text(encoding="utf-8"))
                if isinstance(data, dict):
                    merged.update(data)
            except Exception:
                continue
    return merged


def process_batch(batch_id, items, force=False, preloaded=None):
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    cache_file = CACHE_DIR / f"b15_{batch_id:03d}.json"
    results = {}
    if not force:
        sources = []
        if preloaded:
            sources.append(preloaded)
        if cache_file.is_file():
            try:
                sources.append(json.loads(cache_file.read_text(encoding="utf-8")))
            except Exception:
                pass
        for src in sources:
            for it in items:
                val = src.get(it["id"])
                if val and validate_dragon(it, val) is None:
                    results[it["id"]] = val

    if len(results) == len(items):
        return batch_id, results, "cached"

    retry_hints = {}
    for attempt in range(1, 3):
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

        seen_openings = {v[:7] for v in results.values()}
        for it in missing:
            cand = parsed.get(it["id"])
            if not cand:
                retry_hints[it["id"]] = "未返回该条目，请务必补齐"
                continue
            err = validate_dragon(it, cand)
            if err:
                retry_hints[it["id"]] = err
                continue
            op = cand[:7]
            if op in seen_openings and attempt < 2:
                retry_hints[it["id"]] = f"开头「{op}」与同批重复，请换另一个学术限定开头"
                continue
            seen_openings.add(op)
            results[it["id"]] = cand
            retry_hints.pop(it["id"], None)

        cache_file.write_text(json.dumps(results, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    still_missing = [it["id"] for it in items if it["id"] not in results]
    status = "ok" if not still_missing else f"partial(missing={len(still_missing)}:{still_missing[:5]})"
    return batch_id, results, status


def build_v7_tasks(max_tasks=600):
    """汇总全部现有无重复高质量大白话种子，过滤野生测试题，按 v7 黄金比例分配风格与强度。"""
    rng = random.Random(SEED)
    pool = []
    seen_plain = set()

    def add_seed(scene, plain, role_mode, preferred_style=None, preferred_aggr=None):
        plain = plain.strip()
        if not plain or plain in seen_plain or is_wild_overlap(plain):
            return
        seen_plain.add(plain)
        pool.append({
            "scene": scene,
            "plain": plain,
            "roleMode": role_mode,
            "prefStyle": preferred_style,
            "prefAggr": preferred_aggr,
        })

    # 1. 优先收入 v6 精挑的 240 条高覆盖种子（含极短吐槽、医疗零脑补、客服吐槽/发信区分）
    for r in json.loads((HERE / "v6_seeds_elite.json").read_text(encoding="utf-8"))["seeds"]:
        add_seed(r["scene"], r["plain"], r["roleMode"], r["style"], r["aggressiveness"])

    # 2. 收入 v5 D 组 200 条种子
    for r in json.loads((HERE / "v5_seeds_d.json").read_text(encoding="utf-8"))["seeds"]:
        role = "message" if (r["scene"] == "workplace" and r["style"] == "tldr") else (
            "advise" if r["scene"] in ("medical", "finance", "legal") else "vent"
        )
        add_seed(r["scene"], r["plain"], role, r["style"], r["aggressiveness"])

    # 3. 收入 v3 B 组 250 条种子
    for r in json.loads((HERE / "v3_gpt_heavy_dragon.json").read_text(encoding="utf-8"))["groupB_v3"]:
        role = "message" if (r["scene"] == "workplace" and r["style"] == "tldr") else (
            "advise" if r["scene"] in ("medical", "finance", "legal") else "vent"
        )
        add_seed(r["scene"], r["plain"], role, r["style"], r.get("aggressiveness", "standard"))

    # 均衡截取 max_tasks 条（保留全部 v6 240 条，再从其余按场景均衡抽满 600 条）
    head = pool[:239]
    rest = pool[239:]
    rng.shuffle(rest)
    selected = (head + rest)[:max_tasks]

    tasks = []
    for idx, x in enumerate(selected, 1):
        # 风格分配：真正职场发信(message)归 tldr；其余 65% plain(纯血冰冷学术梗图腔) + 35% sharp(学术+ChatGPT端水融合腔)
        if x["roleMode"] == "message" and x["scene"] == "workplace":
            style = "tldr"
        elif x["prefStyle"] == "sharp" and idx % 3 != 0:
            style = "sharp"
        elif idx % 3 == 0:
            style = "sharp"
        else:
            style = "plain"

        # 强度分配：10% gentle + 55% standard + 35% ruthless
        mod = idx % 20
        if mod in (0, 10):
            aggr = "gentle"
        elif mod in (1, 4, 7, 11, 14, 17, 19):
            aggr = "ruthless"
        else:
            aggr = "standard"

        tasks.append({
            "id": f"V7_{idx:03d}",
            "scene": x["scene"],
            "style": style,
            "aggressiveness": aggr,
            "roleMode": x["roleMode"],
            "plain": x["plain"],
        })
    return tasks


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--workers", type=int, default=DEFAULT_WORKERS)
    parser.add_argument("--batch-size", type=int, default=BATCH_SIZE)
    parser.add_argument("--max-tasks", type=int, default=600)
    parser.add_argument("--limit-batches", type=int, default=0, help="仅跑前 N 批抽检样张，0 表示全跑")
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()

    tasks = build_v7_tasks(args.max_tasks)
    batches = [tasks[i:i + args.batch_size] for i in range(0, len(tasks), args.batch_size)]
    if args.limit_batches > 0:
        batches = batches[:args.limit_batches]

    preloaded = {} if args.force else load_global_cache()
    print(f"Total v7 tasks={len(tasks)}, preloaded={len(preloaded)}, running {len(batches)} batches (size={args.batch_size}) with {args.workers} workers via {MODEL_NAME}", flush=True)
    t0 = time.monotonic()
    all_results = {}
    lock = threading.Lock()
    done_cnt = 0

    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        futs = {pool.submit(process_batch, idx + 1, batch, args.force, preloaded): idx + 1 for idx, batch in enumerate(batches)}
        for fut in as_completed(futs):
            bid, res, status = fut.result()
            with lock:
                all_results.update(res)
                done_cnt += 1
                elapsed = time.monotonic() - t0
                print(f"[{done_cnt:02d}/{len(batches):02d}] batch {bid:03d} -> {status} ({len(res)} items, {elapsed:.1f}s)", flush=True)

    if args.limit_batches > 0:
        print("\n=== V7 SAMPLE INSPECTION ===")
        for it in batches[0]:
            print(f"\n[{it['id']}] ({it['scene']}/{it['style']}/{it['aggressiveness']}/{it['roleMode']})")
            print(f"PLAIN : {it['plain']}")
            print(f"DRAGON: {all_results.get(it['id'], '<MISSING>')}")
        return

    out_rows = []
    missing_ids = []
    for it in tasks:
        dragon = all_results.get(it["id"])
        if not dragon:
            missing_ids.append(it["id"])
            continue
        out_rows.append({**it, "dragon": dragon})

    out_path = HERE / "v7_academic_dragon.json"
    out_path.write_text(
        json.dumps({"generator": MODEL_NAME, "groupV7": out_rows, "missing": missing_ids}, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    for k in ("gentle", "standard", "ruthless"):
        sub = [len(re.sub(r"\s+", "", r["dragon"])) for r in out_rows if r["aggressiveness"] == k]
        if sub:
            print(f"  {k}: {len(sub)} rows, avg={sum(sub)/len(sub):.1f} chars")
    print(f"DONE! Saved {len(out_rows)} groupV7 (missing={len(missing_ids)}) -> {out_path}", flush=True)


if __name__ == "__main__":
    main()
