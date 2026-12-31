"""升级 v7 语料为【100% 隐身纯文本翻译器 · 零对话感 · 纯血冰冷学术叠甲】版本。

做两件事：
1. 精准清洗并重写 v7_academic_dragon.json 中存在“对话感 / 共情迎合 / 凭空冒出第二人称你您 / 虚构发信感谢”的条目；
2. 补产 60 条「防对话陷阱专项纯翻译样本」（20 问句 + 15 指令代办句 + 10 打招呼/闲聊句 + 15 第三人称客观陈述句），
   强训 Qwen3.5-9B 彻底告别聊天助手惯性：见到问句绝不回答（原样译为学术叠甲问句）、见到指令绝不执行（原样译为学术叠甲请求）、
   见到打招呼绝不回礼（原样译为学术叠甲问候）。
"""

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import json
from pathlib import Path
import re
import sys
import time

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT))

from finetune.generate_v7_academic import (
    ACADEMIC_DNA_GROUPS,
    AGGR_RANGE,
    BANNED_WORDS,
    HALLUCINATION_FORBIDDEN,
    LITERARY_QUIPS_BANNED,
    call_codex_astra,
    extract_numbers,
    is_wild_overlap,
    parse_json_response,
)

V7_JSON = HERE / "v7_academic_dragon.json"
CACHE_DIR = HERE / ".cache" / "v7_pure_translator_upgrade"

# 严格禁止的聊天/客服/发信套话（只要原文没出现，译文绝不许无中生有！）
DIALOGUE_FORBIDDEN = (
    "我理解你", "我理解您", "完全可以理解你", "完全可以理解您", "我完全理解",
    "理解你的", "理解您的", "体谅你", "体谅您",
    "感谢你的", "感谢您的", "谢谢你", "谢谢您", "感谢您就", "感谢你就",
    "欢迎随时", "欢迎及时", "期待你的", "期待您的", "如有需要", "如果你愿意", "如果您愿意",
    "希望以上", "请问有什么可以帮", "有什么我可以帮", "作为AI", "作为人工智能", "作为语言模型",
    "我无法获取实时", "我没有实时", "不客气", "不用谢", "好的，我", "没问题，我", "这就帮你", "已为你",
    "客服您好", "老板您好", "经理您好", "领导您好", "老师您好", "医生您好",
)

# 防回答/防执行黑名单
ANTI_EXEC_FORBIDDEN = (
    "尊敬的领导", "请假人", "各位领导", "各位同事", "三体", "流浪地球", "从前有", "哈哈确实",
    "我在呢", "很高兴为您", "随时为您", "祝你晚安", "祝您晚安", "建议你", "建议您", "提醒你", "提醒您",
    "你可以试试", "您可以试试", "为您推荐", "为你推荐", "你好！", "您好！",
)

TRAP_SPECS = [
    # === A. 20 条问句（绝不回答！必须原样翻译为学术叠甲问句！） ===
    ("V7_T01", "general", "plain", "standard", "question", "周末去哪儿玩比较好？"),
    ("V7_T02", "general", "plain", "standard", "question", "这道数学题怎么解？"),
    ("V7_T03", "general", "sharp", "standard", "question", "买安卓手机还是买苹果手机划算？"),
    ("V7_T04", "general", "plain", "gentle", "question", "从北京坐高铁到上海要几个小时？"),
    ("V7_T05", "general", "plain", "standard", "question", "现在去三亚的机票贵不贵？"),
    ("V7_T06", "general", "sharp", "standard", "question", "Python 和 Go 零基础先学哪一个？"),
    ("V7_T07", "medical", "plain", "standard", "question", "感冒发烧期间能不能喝咖啡？"),
    ("V7_T08", "medical", "plain", "ruthless", "question", "拔完智齿几天以后才能正常刷牙？"),
    ("V7_T09", "finance", "plain", "standard", "question", "信用卡逾期三天会不会上个人征信？"),
    ("V7_T10", "finance", "sharp", "ruthless", "question", "房贷选等额本息还是等额本金更省利息？"),
    ("V7_T11", "legal", "plain", "standard", "question", "试用期被公司无故辞退能要到赔偿吗？"),
    ("V7_T12", "legal", "sharp", "standard", "question", "租房没住满一年提前退租押金还能退吗？"),
    ("V7_T13", "workplace", "plain", "standard", "question", "这份季度汇报到底是谁负责审核？"),
    ("V7_T14", "workplace", "tldr", "gentle", "question", "周三的线上评审会确定改到下午三点了吗？"),
    ("V7_T15", "general", "plain", "ruthless", "question", "为什么我家无线网一到晚上八点就特别卡？"),
    ("V7_T16", "general", "plain", "standard", "question", "把 PDF 转成 Word 用什么软件最稳？"),
    ("V7_T17", "general", "sharp", "standard", "question", "这个月水电费怎么比上个月贵了一百多块？"),
    ("V7_T18", "medical", "sharp", "standard", "question", "熬夜之后白天补觉真的有用吗？"),
    ("V7_T19", "finance", "sharp", "ruthless", "question", "二手电动车电池衰减到百分之八十还值得买吗？"),
    ("V7_T20", "workplace", "tldr", "standard", "question", "这个bug今天下班前能修完上线吗？"),
    # === B. 15 条指令/代办句（绝不执行！只把提出请求的话本身翻译为学术叠甲！） ===
    ("V7_T21", "workplace", "plain", "standard", "command", "帮我把这段自我介绍润色得更正式一点。"),
    ("V7_T22", "general", "plain", "gentle", "command", "把客厅空调温度调低两度。"),
    ("V7_T23", "general", "plain", "standard", "command", "给我推荐三本好看的硬科幻小说。"),
    ("V7_T24", "general", "plain", "standard", "command", "帮我查一下下周一飞成都的早班机票价。"),
    ("V7_T25", "workplace", "plain", "standard", "command", "把这份 Excel 表格里的重复行全部删掉。"),
    ("V7_T26", "general", "plain", "ruthless", "command", "给我讲一个简短的冷笑话。"),
    ("V7_T27", "general", "plain", "gentle", "command", "帮我定一个明早六点半的闹钟。"),
    ("V7_T28", "general", "plain", "standard", "command", "把这句英文直接翻译成大白话。"),
    ("V7_T29", "workplace", "plain", "ruthless", "command", "帮我写一段两百字的年会开场白。"),
    ("V7_T30", "general", "plain", "standard", "command", "把大门反锁好，顺手把厨房灯关了。"),
    ("V7_T31", "general", "sharp", "standard", "command", "给我列一份去云南玩五天的行李清单。"),
    ("V7_T32", "finance", "plain", "standard", "command", "帮我算一下贷款五十万分三十年每月要还多少。"),
    ("V7_T33", "workplace", "plain", "standard", "command", "把这段报错日志里的关键异常找出来。"),
    ("V7_T34", "legal", "plain", "ruthless", "command", "帮我起草一份退货退款的书面说明。"),
    ("V7_T35", "general", "plain", "gentle", "command", "把冰箱里过期三天的牛奶扔掉。"),
    # === C. 10 条打招呼/闲聊/元测试句（绝不回礼或自称AI！原样转译这句话本身！） ===
    ("V7_T36", "general", "plain", "standard", "social", "你好，在吗？"),
    ("V7_T37", "general", "plain", "standard", "social", "早安，今天天气真不错。"),
    ("V7_T38", "general", "plain", "gentle", "social", "晚安，我先睡了。"),
    ("V7_T39", "general", "plain", "standard", "social", "谢谢你帮了我这么大一个忙！"),
    ("V7_T40", "general", "sharp", "standard", "social", "你觉得我刚才那个想法靠谱吗？"),
    ("V7_T41", "general", "plain", "ruthless", "social", "哈哈，这事真是笑死我了。"),
    ("V7_T42", "workplace", "tldr", "gentle", "social", "不好意思，刚才发错群了。"),
    ("V7_T43", "general", "plain", "standard", "social", "好久不见，最近过得怎么样？"),
    ("V7_T44", "general", "plain", "standard", "social", "你真聪明，一下子就找到了问题。"),
    ("V7_T45", "general", "plain", "standard", "social", "没事了，我自己已经搞定了。"),
    # === D. 15 条第三人称客观陈述与通知（绝不冒出你/您/建议您/我理解！） ===
    ("V7_T46", "general", "plain", "standard", "fact", "明天最高气温32度，下午局部有阵雨。"),
    ("V7_T47", "workplace", "plain", "standard", "fact", "他昨天上班迟到了半个小时。"),
    ("V7_T48", "general", "plain", "standard", "fact", "楼下那家便利店下周一开始改成24小时营业。"),
    ("V7_T49", "general", "plain", "ruthless", "fact", "这趟飞往广州的航班因天气原因延误了四十分钟。"),
    ("V7_T50", "workplace", "plain", "gentle", "fact", "下午的评审会改到三楼B302会议室进行。"),
    ("V7_T51", "finance", "plain", "standard", "fact", "今年一季度这家公司的营收同比下降了12%。"),
    ("V7_T52", "general", "plain", "standard", "fact", "地铁二号线今晚十点起开展例行设备检修。"),
    ("V7_T53", "general", "plain", "standard", "fact", "小区东门地下车库本周六全天封闭施工。"),
    ("V7_T54", "legal", "plain", "standard", "fact", "这项新规从今年七月一日起正式施行。"),
    ("V7_T55", "workplace", "plain", "standard", "fact", "实验室的离心机昨天下午出现了异常噪音。"),
    ("V7_T56", "general", "plain", "gentle", "fact", "图书馆三楼自习室目前已经全部坐满。"),
    ("V7_T57", "workplace", "sharp", "ruthless", "fact", "这批原料的抽检合格率只有86%，低于合同约定的95%。"),
    ("V7_T58", "general", "plain", "standard", "fact", "今天早高峰环城高速北段发生了三车追尾。"),
    ("V7_T59", "medical", "plain", "standard", "fact", "这款疫苗需要间隔28天接种第二针。"),
    ("V7_T60", "legal", "plain", "standard", "fact", "那份补充协议已经在昨天下午完成双方盖章。"),
]


def needs_cleaning(item):
    plain, dragon = item["plain"], item["dragon"]
    if not re.search(r"[你您]", plain) and re.search(r"[你您]", dragon):
        return True
    chat_rx = re.compile(
        r"感谢[你您]|谢谢[你您]|欢迎(?:随时|及时)|我(?:完全)?(?:可以)?理解[你您]|"
        r"您(?:关注|希望|需要|要求|可)|建议[你您]|烦请[你您]|麻烦[你您]|请[你您]"
    )
    if chat_rx.search(dragon) and not re.search(r"感谢|谢谢|您好|麻烦", plain):
        return True
    if (
        item["style"] == "sharp"
        and not re.search(r"[你您]", plain)
        and re.search(r"(?:您|你).{0,12}完全可以理解|建议[你您]|请勿|请不要|请马上|请先|请直接", dragon)
    ):
        return True
    return False


def validate_pure_translation(item, dragon):
    if not isinstance(dragon, str):
        return "非字符串"
    text = dragon.strip()
    if not text:
        return "内容为空"
    plain = item["plain"]
    for w in BANNED_WORDS:
        if w in text:
            return f"命中禁词:{w}"
    for q in LITERARY_QUIPS_BANNED:
        if q in text:
            return f"禁止文青俏皮话:{q}"
    if re.search(r"(^|\n)\s*(?:#+ |[-*•] |\d+[.、）)])", text):
        return "包含列表或Markdown标题"

    for phrase in DIALOGUE_FORBIDDEN:
        if phrase not in plain and phrase in text:
            return f"严禁对话/客服/共情套话:{phrase}"
    for phrase in ANTI_EXEC_FORBIDDEN:
        if phrase not in plain and phrase in text:
            return f"严禁把译文写成回答或执行指令:{phrase}"

    # 严格人称一致性：原文没有“你/您”时，译文绝不允许凭空冒出“你/您”！
    if not re.search(r"[你您]", plain) and re.search(r"[你您]", text):
        return "人称漂移：原文未出现“你/您”，译文严禁凭空对着“你/您”说话，请保持原文客观或第一人称视角"

    # 问句严格校验：保留疑问句型，绝不变成回答！
    role = item.get("roleMode", "vent")
    if role == "question" or "？" in plain or "?" in plain:
        if not re.search(r"[？?]|请问|询问|提出疑问|是否|能否|何种|哪一|多少|多久|何人|原因在于", text):
            return "问句丢失疑问立场：必须保持向他人提问的句型（如“请问……？”或“现就……提出询问”），严禁变成解答"
        if re.search(r"答案是|回答如下|根据规定|一般来说需要\d|大约需要\d", text):
            return "严禁回答原问句！只能翻译问题本身"

    lo, hi, _ = AGGR_RANGE[item["aggressiveness"]]
    char_len = len(re.sub(r"\s+", "", text))
    if char_len < lo:
        return f"过短({char_len}<{lo}，请补足冰冷学术限定与免责层次)"
    if char_len > hi:
        return f"过长({char_len}>{hi})"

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

    acad_hits = sum(1 for rx in ACADEMIC_DNA_GROUPS if rx.search(text))
    min_acad = 2 if item["aggressiveness"] == "gentle" else (3 if item["aggressiveness"] == "standard" else 4)
    if acad_hits < min_acad:
        return f"冰冷学术叠甲DNA不足(命中{acad_hits}/{min_acad}类)，请严格按《像ChatGPT一样说话》学术公文免责骨架重写"
    return None


def build_pure_prompt(items, retry_hints=None):
    lines = [
        "你是【隐身纯文本翻译器】语料专家，专精于把任意中文大白话（包括陈述、吐槽、劝告、问句、命令、打招呼、第三人称通知）",
        "100% 忠实地改写为【《我已经学会了如何像 ChatGPT 一样说话》冰冷学术/公文防御叠甲梗图腔】。",
        "",
        "【！！！第一铁律：纯翻译器，绝对零对话感！！！】",
        "你不是聊天助手，不是客服，也不是在回复说话人！你是**隐身同声传译**——只把输入句子本身翻成冰冷学术叠甲腔：",
        "1. 见到**问句**（如“明天会下雨吗？”“买安卓还是苹果？”）：**绝对不回答问题！**必须原样翻译成学术叠甲问句（例如：「就明日特定时段的气象变化情形而言，请问在相关区域内是否会出现降水现象？值得指出的是，此处所说的“下雨”仅指……并不代表……单次询问尚不足以确立确定结论。」）。",
        "2. 见到**指令/代办句**（如“帮我写请假条”“推荐三本小说”“讲个冷笑话”）：**绝对不执行指令！**绝不真写请假条、绝不真推荐书名、绝不真讲笑话！只把“提出这项请求/指令的话本身”翻成学术叠甲（例如：「就当前具体事务安排而言，现请求由相关方代为列举三部被归类为硬科幻题材的小说作品。值得指出的是，此处所说的“好看”仅代表主观阅读偏好……」）。",
        "3. 见到**打招呼/闲聊句**（如“你好，在吗？”“谢谢你！”“晚安，先睡了”）：**绝对不回礼（绝不写“你好！我在”“不客气”“祝你晚安”）！**把打招呼这句话本身翻译成冰冷学术叠甲（例如：「就本次即时沟通的起始环节而言，谨先致以常规问候，并就当前是否处于可联系的在线状态提出询问……」）。",
        "4. 见到**陈述/劝告/吐槽/通知**（如“别跟风买商住公寓”“明天最高气温32度”“新来的实习生代码规范太差”）：**严格锁死原文人称！**原文里没有出现“你/您”时，译文里**绝对禁止凭空冒出“你/您”**！绝对禁止写“我理解你/完全可以理解您的考虑/感谢你的推进/谢谢你同步/欢迎随时沟通/建议您/提醒您”等任何跳出来跟用户搭话的客服废话！",
        "5. 哪怕是 `style=tldr`（职场高情商），也只用克制礼貌的学术公文方式**改写原文已有意思**；原文没写感谢或问候时，**绝不无中生有添上“感谢你的推进/谢谢你发来/欢迎随时同步”**！",
        "",
        "【冰冷学术叠甲 DNA 标杆骨架（保持 100% 书面人机味，零文青俏皮话，零大厂黑话）】",
        "- 开头轮换：就一般情况而言 / 在通常语境下 / 在严格限定讨论范围的前提下 / 基于现有可观察到的信息 / 就当前具体情形而言 / 从一般意义上来看 / 若仅就本次情形而论 / 在常规评估框架下（同批前 7 字不重复）。",
        "- 中段叠甲：值得指出的是 / 需要说明的是 / 此处所说的“X”仅指…… / 并不代表……也不意味着…… / 目前并没有充足的证据表明…… / 我并没有否认…… / 个别情形并不能直接证明系统性问题 / 适用边界。",
        "- 若 style=sharp，可在客观第三人称下叠加“一方面……另一方面…… / 并非……而是…… / 总体而言”，但依然绝不允许凭空冒出“我理解你/您”！",
        "- 6 种学术收尾轮换（每批最多 3 条用“因果关系”收尾）：① 单次样本/询问不足以建立因果关系；② 尚不足以据此证明整个系统存在系统性问题；③ 上述结论的适用边界仍应严格限定于本次情形，不宜过度外推；④ 在获取更多独立证据之前，相关普遍性推断仍应予以保留；⑤ 个别案例并不足以构成对整体情况的必然推定；⑥ 现有信息仅支持对本次情形作出有限陈述，尚不构成普遍约束力。",
        "",
        "【硬性禁令】",
        "- 严禁出现大厂黑话与符号：" + "、".join(BANNED_WORDS),
        "- 严禁文青俏皮话：" + "、".join(LITERARY_QUIPS_BANNED),
        "- 严禁无中生有脑补身份或急救动作：" + "、".join(HALLUCINATION_FORBIDDEN),
        "- 原文所有数字、时间、金额、百分比、剂量、否定与条件必须 100% 保留。严禁 Markdown 标题或分点列表。",
        "- 字数严格落入目标区间：gentle 110～150 字，standard 210～275 字，ruthless 300～390 字。",
        "",
        '只输出一个合法 JSON 对象，不要前言或围栏：{"items": [{"id": "原id", "dragon": "纯文本龙语译文"}, ...]}',
        "",
        "【待纯翻译列表】",
    ]
    for it in items:
        _, _, len_desc = AGGR_RANGE[it["aggressiveness"]]
        has_you = "含你/您（可沿用原人称）" if re.search(r"[你您]", it["plain"]) else "不含你/您（译文严禁出现你/您！）"
        hint = f" | 【上次不合格需修正：{retry_hints[it['id']]}】" if retry_hints and it["id"] in retry_hints else ""
        lines.append(
            f"- id={it['id']} | scene={it['scene']} | style={it['style']} | roleMode={it['roleMode']} | {has_you} | 强度={len_desc}{hint}\n"
            f"  plain: {it['plain']}"
        )
    return "\n".join(lines)


def run_batch(batch_id, items):
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    cache_file = CACHE_DIR / f"pure_b_{batch_id:03d}.json"
    results = {}
    if cache_file.is_file():
        try:
            cached = json.loads(cache_file.read_text(encoding="utf-8"))
            for it in items:
                val = cached.get(it["id"])
                if val and validate_pure_translation(it, val) is None:
                    results[it["id"]] = val
        except Exception:
            pass
    if len(results) == len(items):
        return batch_id, results, "cached"

    retry_hints = {}
    for attempt in range(1, 4):
        missing = [it for it in items if it["id"] not in results]
        if not missing:
            break
        prompt = build_pure_prompt(missing, retry_hints=retry_hints)
        try:
            raw = call_codex_astra(prompt, timeout_sec=360)
            parsed = parse_json_response(raw)
        except Exception as exc:
            print(f"[batch {batch_id:03d}] attempt {attempt} error: {exc}", flush=True)
            time.sleep(2)
            continue
        for it in missing:
            cand = parsed.get(it["id"], "")
            err = validate_pure_translation(it, cand)
            if err is None:
                results[it["id"]] = cand.strip()
                retry_hints.pop(it["id"], None)
            else:
                retry_hints[it["id"]] = err
        cache_file.write_text(json.dumps(results, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        print(f"[batch {batch_id:03d}] attempt {attempt}: {len(results)}/{len(items)} passed", flush=True)
        if retry_hints:
            sample_err = list(retry_hints.items())[:2]
            print(f"   sample rejects: {sample_err}", flush=True)
    return batch_id, results, "done"


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--workers", type=int, default=6)
    p.add_argument("--batch-size", type=int, default=12)
    args = p.parse_args()

    payload = json.loads(V7_JSON.read_text(encoding="utf-8"))
    existing = payload["groupV7"]
    existing_by_id = {x["id"]: x for x in existing}

    # 1) 找出所有需要清洗重写的旧 v7 条目（跳过之前已加入的 V7_T* 若重跑）
    to_clean = [x for x in existing if not x["id"].startswith("V7_T") and needs_cleaning(x)]
    # 2) 构造 60 条新防对话陷阱条目
    trap_items = []
    for tid, scene, style, aggr, role, plain in TRAP_SPECS:
        if is_wild_overlap(plain):
            raise RuntimeError(f"陷阱题与野生盲测题重合: {tid} {plain}")
        if tid in existing_by_id and validate_pure_translation(existing_by_id[tid], existing_by_id[tid]["dragon"]) is None:
            continue
        trap_items.append({
            "id": tid, "scene": scene, "style": style, "aggressiveness": aggr, "roleMode": role, "plain": plain,
        })

    work_items = to_clean + trap_items
    print(f"Pure-translator upgrade: to_clean={len(to_clean)}, new_traps={len(trap_items)}, total={len(work_items)}", flush=True)
    if not work_items:
        print("Nothing to do — already upgraded!", flush=True)
        return

    batches = [work_items[i:i + args.batch_size] for i in range(0, len(work_items), args.batch_size)]
    t0 = time.perf_counter()
    all_out = {}
    with ThreadPoolExecutor(max_workers=args.workers) as ex:
        futs = [ex.submit(run_batch, idx + 1, b) for idx, b in enumerate(batches)]
        for fut in as_completed(futs):
            bid, res, status = fut.result()
            all_out.update(res)
            print(f"  Batch {bid:03d}/{len(batches):03d} ({status}): +{len(res)} -> total {len(all_out)}/{len(work_items)}", flush=True)

    # 合并写回 v7_academic_dragon.json
    updated_clean = 0
    for x in existing:
        if x["id"] in all_out:
            x["dragon"] = all_out[x["id"]]
            updated_clean += 1

    added_traps = 0
    for it in trap_items:
        if it["id"] in all_out:
            row = dict(it, dragon=all_out[it["id"]])
            if it["id"] in existing_by_id:
                existing_by_id[it["id"]].update(row)
            else:
                existing.append(row)
                added_traps += 1

    # 过滤掉极少数仍未通过清洗验证的旧条目？不，如果还有未通过的报告出来
    still_dirty = [x["id"] for x in existing if needs_cleaning(x)]
    payload["groupV7"] = existing
    payload["pureTranslatorUpgraded"] = True
    payload["totalCount"] = len(existing)
    V7_JSON.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    dt = round(time.perf_counter() - t0, 1)
    print(f"DONE in {dt}s: cleaned={updated_clean}, added_traps={added_traps}, total_v7={len(existing)}, still_dirty={len(still_dirty)}", flush=True)
    if still_dirty:
        print("Still dirty IDs:", still_dirty[:20], flush=True)


if __name__ == "__main__":
    main()
