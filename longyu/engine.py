"""本地规则翻译、原文批注及报告计数。所有区间均为左闭右开的字符下标。"""

from dataclasses import dataclass
from math import floor
import re

from .patterns import CATEGORIES, CATEGORY_BY_ID, FILLER_RULES, PATTERNS, _compile
from .reverse import FRAMING_RULES, SCENES, SCENE_NAMES, compose_dragon, detect_scene, reverse_style


DIRECTIONS = ("auto", "to_plain", "to_dragon")
RESOLVED_DIRECTIONS = DIRECTIONS[1:]
STYLES = ("auto", "plain", "sharp", "tldr")
RESOLVED_STYLES = STYLES[1:]
INTENSITIES = ("gentle", "standard", "ruthless")
_NO_POINTS = "原文几乎没有实质建议，主要是防御性铺垫和客套话。"
_OPTION_META = frozenset(r"\{}()[]^$+*?.")
_UNSUPPORTED_CUSTOM = _compile(r"[)\]][+*{?]|\\[1-9]|\(\?")


def _custom_matcher(pattern):
    delimiter = pattern.rfind("/")
    if pattern.startswith("/") and delimiter > 0:
        flags, source = pattern[delimiter + 1:], pattern[1:delimiter]
        if (set(flags) - set("igu") or len(set(flags)) != len(flags)
                or _OPTION_META.intersection(source)):
            raise ValueError("只支持字面量或 /甲|乙/i 形式的字面选项")
        options = source.split("|")
        if not all(options):
            raise ValueError("匹配选项不能为空")
        source = "|".join(re.escape(word) for word in sorted(options, key=len, reverse=True))
        return _compile(source, re.IGNORECASE if "i" in flags else 0)

    # 检查常见的误填形式。即使括号配对成功，也只编译转义后的字面词。
    if _UNSUPPORTED_CUSTOM.search(pattern):
        raise ValueError("不支持分组量词、断言或反向引用")
    stack = []
    escaped = False
    pairs = {")": "(", "]": "[", "}": "{"}
    for char in pattern:
        if escaped:
            escaped = False
        elif char == "\\":
            escaped = True
        elif stack and stack[-1] == "[" and char != "]":
            continue
        elif char in "([{":
            stack.append(char)
        elif char in pairs and (not stack or stack.pop() != pairs[char]):
            raise ValueError("疑似正则的括号或转义不完整")
    if escaped or stack or (len(pattern) > 1 and pattern[0] in "*+?"):
        raise ValueError("疑似正则的括号或转义不完整")
    return _compile(re.escape(pattern))


def validate_custom_rules(custom_rules):
    """返回可使用的编译规则及逐条中文告警。保留输入顺序作为同区间的优先级。"""
    rules, warnings = [], []
    if custom_rules is None:
        return {"rules": rules, "warnings": warnings}
    if not isinstance(custom_rules, list):
        return {"rules": [], "warnings": ["自定义规则应为数组，已跳过。"]}
    if len(custom_rules) > 32:
        warnings.append("最多接受 32 条自定义规则，多出的已跳过。")
    for index, entry in enumerate(custom_rules[:32], 1):
        entry = entry if isinstance(entry, dict) else {}
        pattern = entry.get("pattern")
        category = entry.get("category", "bureaucracy")
        replacement = entry.get("replacement", "")
        subtext = entry.get("subtext", "按你的规则精简这段话。")
        try:
            if not isinstance(pattern, str) or not pattern.strip() or len(pattern) > 128:
                raise ValueError("匹配词须为 1 至 128 个字符")
            if not isinstance(category, str) or category not in CATEGORY_BY_ID:
                raise ValueError("类别不在五种防御类别内")
            if not isinstance(replacement, str) or len(replacement) > 256:
                raise ValueError("替换文案须为 256 字符以内的文字")
            if not isinstance(subtext, str) or not subtext.strip() or len(subtext) > 160:
                raise ValueError("潜台词须为 160 字符以内的文字")
            rules.append({
                "id": f"custom-{index}", "category": category, "regex": _custom_matcher(pattern),
                "pattern": pattern, "subtext": subtext.strip(), "plainReplacement": replacement,
                "sharpReplacement": replacement, "role": "custom", "severity": 3,
                "action": "simplified" if replacement else "removed",
            })
        except ValueError as error:
            warnings.append(f"第 {index} 条自定义规则已跳过，{error}。")
    return {"rules": rules, "warnings": warnings}


@dataclass(slots=True)
class _Hit:
    start: int
    end: int
    rule: dict


def _find_matches(text, custom_rules, extended=False):
    candidates = [_Hit(m.start(), m.end(), rule)
                  for rule in (*custom_rules, *PATTERNS, *(FRAMING_RULES if extended else ()))
                  for m in rule["regex"].finditer(text)]
    # 批注不覆盖能实际参与翻译的规则，包括用户词典。
    candidates.sort(key=lambda h: (h.rule.get("role") == "evidence", h.start - h.end, -h.rule["severity"], h.start))
    occupied = bytearray(len(text))
    accepted = []
    for hit in candidates:
        if occupied.find(b"\x01", hit.start, hit.end) < 0:
            occupied[hit.start:hit.end] = b"\x01" * (hit.end - hit.start)
            accepted.append(hit)
    return sorted(accepted, key=lambda h: h.start)


def count_characters(text):
    return sum(not char.isspace() for char in text)


def calculate_metrics(original_text, translated_text, highlights, direction="to_plain", *, automatic=False):
    original, translated = count_characters(original_text), count_characters(translated_text)
    counts = dict.fromkeys(CATEGORY_BY_ID, 0)
    covered = weight = 0
    for hit in highlights:
        category = hit["category"]
        counts[category] += 1
        covered += count_characters(hit["text"])
        weight += hit["severity"] * CATEGORY_BY_ID[category]["weight"]
    size = max(translated if direction == "to_dragon" else original, 1)
    variety = sum(count > 0 for count in counts.values())
    score = floor(57 * min(1, covered / size / 0.7) + 31 * min(1, weight * 8 / size)
                  + 12 * min(variety / 3, 1) + 0.5)
    if automatic or direction == "to_dragon":
        # 短句很容易占满覆盖率。自动诊断同时看实际命中权重，让一层客套和多层叠甲有区分。
        score = min(score, round(100 * weight / (weight + 3)))
    levels = ("清爽人话", "微醺AI味", "标准龙语", "重度叠甲", "满级太极宗师")
    return {
        "originalChars": original, "translatedChars": translated,
        "compressionRatio": max(0, floor(100 * (1 - translated / original) + 0.5)) if original else 0,
        "expansionRatio": max(0, round(100 * (translated - original) / original)) if original else 0,
        "dragonScore": score, "dragonLevel": levels[sum(score >= n for n in (15, 40, 65, 85))],
        "hitCount": len(highlights), "categoryCounts": counts,
    }


def report_metrics(result):
    automatic = "auto" in (result.get("requestedDirection"), result.get("requestedStyle"))
    return calculate_metrics(result["originalText"], result["translatedText"], result["highlights"],
                             result.get("direction", "to_plain"), automatic=automatic)


_BREAKS = _compile(r"""\r\n|[\r\n]|(?:[。！？!?；;]+|\.{1,3}(?=\s|$))["”’」』]*|"""
                   r"[，,][ \t]*(?:但是|但|不过|然而|but(?a:\b)[ \t]*|(?=你可以|您可以|可以直接|you can(?a:\b)))",
                   re.IGNORECASE)
_URL_LEFT = _compile(r"(?a:[\w/-])")
_URL_RIGHT = _compile(r"(?a:[\w=])")
_ABBREVIATION = _compile(r"(?a:\b)(?:e\.g|i\.e|mr|mrs|ms|dr|prof|vs)\.$", re.IGNORECASE)
_LIST_NUMBER = _compile(r"\s*[0-9]{1,4}")


def _sentences(text, hits):
    start = first = cursor = paragraph = 0
    refused = False
    for match in _BREAKS.finditer(text):
        at, after = match.span()
        ending = match[0]
        while cursor < len(hits) and hits[cursor].end <= at:
            refused |= hits[cursor].rule["role"] == "refusal"
            cursor += 1
        if cursor < len(hits) and hits[cursor].start < after:
            continue
        if ending[0] in "，," and not refused:
            continue
        if (ending in ("?", "!") and at and _URL_LEFT.match(text, at - 1)
                and _URL_RIGHT.match(text, after)):
            continue
        if ending == "." and (_ABBREVIATION.search(text[max(0, at - 6):after])
                              or (at - start < 12 and _LIST_NUMBER.fullmatch(text, start, at))):
            continue
        if start < at:
            yield start, at, ending, paragraph, hits[first:cursor]
        paragraph += ending[0] in "\r\n"
        start, first, refused = after, cursor, False
    if start < len(text):
        yield start, len(text), "", paragraph, hits[first:]


_EMPTY_PARTS = set("""
我 我们 这 这也 这两种选择 这两种做法 两者 二者 它们 两种选择 这个问题的答案
好的 当然 对此 确实 是的 的 了 这一点 这一问题 关于这个问题 如有需要 如有疑问 结合起来看
但 但是 不过 然而 同时 并且 也 和 以及 所以 因此 最后 首先 其次 很抱歉 抱歉 对不起 很遗憾
遗憾的是 and but that however
""".split()) | {""}
_SPLIT_PADDING = _compile(r"""[\s，,。；;：:、！？!?…“”"'（）()]+""")
_CLEANUPS = [
    (_compile(r"^(?:[-*+•▪](?:[ \t]+|$)|[0-9]{1,4}(?:[、)）]|\.(?=[ \t]|$))[ \t]*)"), ""),
    (_compile(r"^[\s，,。；;：:、！？!?]+"), ""),
    (_compile(r"^(?:(?:但是|但|然而|并且|而且|同时|不过|此外|因此|所以|以及|but|and|however)[，,][ \t]*)+", re.I), ""),
    (_compile(r"[ \t]+"), " "),
    (_compile(r"[，,、；;：][ \t]*(?=[，,、。！？；;：:])"), ""),
    (_compile(r"([。！？])[，,、；;]+"), r"\1"),
    (_compile(r"(?<![，,、；;：:])[，,、；;：:]+$"), ""),
]
_SUBSTANTIVE_TOPIC = _compile(r"如果|若|除非|一旦|只要|只有|取决于|要看|需要|必须|应该|已经|表明|认为|发现|还是(?:得|不够|不足)|了$")
_CHOICE = _compile(r"^(?:要不要|是否).|.还是.")
_ALNUM = _compile(r"[^\W_]")
_HAN = (r"[\u2e80-\u2e99\u2e9b-\u2ef3\u2f00-\u2fd5\u3005\u3007\u3021-\u3029\u3038-\u303b"
        r"\u3400-\u4dbf\u4e00-\u9fff\uf900-\ufa6d\ufa70-\ufad9\U00016fe2\U00016fe3"
        r"\U00016ff0-\U00016ff1\U00020000-\U0002a6df\U0002a700-\U0002b739\U0002b740-\U0002b81d"
        r"\U0002b820-\U0002cea1\U0002ceb0-\U0002ebe0\U0002ebf0-\U0002ee5d\U0002f800-\U0002fa1d"
        r"\U00030000-\U0003134a\U00031350-\U000323af]")
_HAS_HAN = _compile(_HAN)
_LEADING_JOIN = _compile(r"^(?:但是|并且|而且|然而|因此|所以|不过|但)(?=" + _HAN + ")")


def _clean(value):
    value = value.strip()
    for regex, replacement in _CLEANUPS:
        value = regex.sub(replacement, value)
    return value.strip()


def _only_topic(gap):
    topic = _clean(gap)
    if not topic:
        return True
    if len(topic) > 32 or not all(c.isalnum() or c == " " for c in topic) or _SUBSTANTIVE_TOPIC.search(topic):
        return False
    return bool(_CHOICE.search(topic) or (len(topic) <= 10 and not topic.startswith(("请", "先", "别"))
                                          and gap.rstrip()[-1].isalnum()))


def _simplify(text, intensity):
    for rule in FILLER_RULES:
        text = rule["regex"].sub(rule.get(intensity, rule["replacement"]), text)
    return text


_TERMS = {
    "remote work": "远程办公", "working remotely": "远程办公", "working from home": "在家办公",
    "office work": "坐班", "working in the office": "坐班", "exercise": "运动", "walking": "散步",
    "a pilot program": "小规模试点", "automation": "自动化", "testing": "测试", "this approach": "这个做法",
    "it": "这样做", "commuting time": "通勤时间", "commute time": "通勤时间", "time": "时间", "money": "钱",
    "costs": "成本", "risk": "风险", "errors": "错误", "flexibility": "灵活性", "productivity": "工作效率",
    "team communication": "团队沟通", "collaboration": "协作", "face-to-face collaboration": "面对面协作",
    "sleep": "睡眠", "your hours": "你的工时", "your results": "结果", "your expenses": "你的开支",
    "progress": "进度", "feedback": "反馈", "breaks": "休息", "a small pilot": "小规模试点",
    "discipline": "自律", "self-discipline": "自律", "more flexibility": "更大的灵活性",
}
_VERBS = {
    "save": "节省", "improve": "改善", "reduce": "减少", "increase": "增加", "offer": "提供",
    "provide": "提供", "require": "需要", "track": "记录", "record": "记下", "check": "检查",
    "compare": "比较", "review": "回顾", "try": "试试",
}
_QUANTITIES = {"one": "一", "two": "两", "three": "三", "four": "四", "five": "五", "ten": "十"}
_UNITS = {"day": "天", "week": "周", "hour": "小时", "minute": "分钟", "month": "个月"}
_COMPARISONS = {
    "is cheaper": "更便宜", "costs less": "花钱少", "costs more": "花钱多", "takes longer": "更费时间",
    "is faster": "更快", "is slower": "更慢", "is more expensive": "更贵", "takes less time": "更省时间",
}
_MODALS = {"can": "能", "may": "可能", "might": "可能", "cannot": "不能", "can't": "不能", "does not": "不会"}
_EN_START = _compile(r"[a-z]", re.I)
_EN_OBJECT = _compile(r"[ \t]+[a-z]", re.I)
_COMPARATIVE = _compile(r"(?:it|this|that) (.{1,24})")
_EN_FACT = _compile(r"([a-z -]{1,56}?) (?:(can|may|might|cannot|can't|does not) )?"
                    r"(saves?|improves?|reduces?|increases?|offers?|provides?|requires?) (.{1,72})")
_EN_ACTION = _compile(r"(try|track|record|check|review|compare) (.{1,64}?)"
                      r"(?: (?:for )?([0-9]{1,5}|one|two|three|four|five|ten) "
                      r"(days?|weeks?|hours?|minutes?|months?)( a week| a day)?)?")


def _localize(clause):
    if not _EN_START.match(clause) or _HAS_HAN.search(clause):
        return clause
    normalized = clause.lower().replace("’", "'")
    comparison = _COMPARATIVE.fullmatch(normalized)
    if comparison and comparison[1] in _COMPARISONS:
        return "这样" + _COMPARISONS[comparison[1]]
    fact = _EN_FACT.fullmatch(normalized)
    if fact and fact[1] in _TERMS and fact[4] in _TERMS:
        return _TERMS[fact[1]] + _MODALS.get(fact[2], "") + _VERBS[fact[3].removesuffix("s")] + _TERMS[fact[4]]
    action = _EN_ACTION.fullmatch(normalized)
    if action and action[2] in _TERMS:
        verb, obj = _VERBS[action[1]], _TERMS[action[2]]
        if not action[3]:
            return verb + obj
        duration = _QUANTITIES.get(action[3], action[3]) + _UNITS[action[4].removesuffix("s")]
        if action[5]:
            period = "每周" if action[5] == " a week" else "每天"
            if action[1] == "try":
                return verb + period + duration + obj
            return period + duration + verb + obj
        return "连续" + duration + verb + obj
    return "原文要点：" + clause


_QUOTES = '"”’」』'
_TURN = _compile(r"[，,][ \t]*(?:但是|但|可是|不过)[，, ]*")


def _finish(body, ending):
    if body.rstrip(_QUOTES).endswith(tuple("。！？!?…")):
        return body
    stop = "？" if any(c in ending for c in "?？") else "！" if any(c in ending for c in "!！") else "。"
    return body + stop + ending[len(ending.rstrip(_QUOTES)):]


def _join_sides(left, right):
    prefix = "原文要点："
    if right.startswith(prefix):
        if left.startswith(prefix):
            return "两边的取舍：" + left[len(prefix):] + "；" + right[len(prefix):]
        return left + "；另一点是：" + right[len(prefix):]
    return left + "，但" + right


def _comparison(body, roles):
    if "first" in roles or "second" in roles:
        split = body.rfind("另一方面") if "second" in roles else -1
        left = _clean((body[:split] if split >= 0 else body).replace("一方面", "", 1))
        right = _clean(body[split + 4:]) if split >= 0 else ""
        if left and right:
            return _join_sides(_localize(left), _localize(right)), "paired"
        return _localize(left or right), "first" if "first" in roles else "second"
    if body.startswith(("虽然", "尽管")) and (turn := _TURN.search(body)):
        left, right = _clean(body[2:turn.start()]), _clean(body[turn.end():])
        if left and right:
            return left + "，但" + right, "paired"
    return _localize(body), ""


def _gentle(rule):
    if rule["id"] in ("empathy", "en-empathy"):
        return "我理解你的感受"
    phrases = {"custom": "", "closing": "希望有用", "advice": rule["plainReplacement"], "service": "抱歉让你久等了"}
    if rule["role"] in phrases:
        return phrases[rule["role"]]
    return {"flattery": "谢谢提问", "disclaimer": "仅供参考", "bothsides": "要看情况",
            "refusal": "请注意分寸"}.get(rule["category"], "")


@dataclass(slots=True)
class _Record:
    text: str
    paragraph: int
    side: str = ""
    fact: bool = False
    refused: bool = False
    padding: bool = False


def _render(text, sentence, intensity):
    start, end, ending, paragraph, hits = sentence
    words, residue = [], []
    only_removals = all(h.rule["action"] == "removed" for h in hits)
    roles = {h.rule["role"] for h in hits}
    cursor, topic_rule = start, None
    for hit in hits:
        gap, rule = text[cursor:hit.start], hit.rule
        if gap:
            words.append(_simplify(gap, intensity))
        words.append(text[hit.start:hit.end] if rule["role"] == "englishModifier" else rule["plainReplacement"])
        if rule["id"] == "en-decline" and _EN_OBJECT.match(text, hit.end, end):
            words.append("，原文所指的是：")
        if only_removals and rule["id"] == "no-answer" and _only_topic(gap):
            topic_rule = rule
        else:
            residue.append(gap)
        if rule["role"] in ("custom", "status"):
            residue.append(rule["plainReplacement"])
        cursor = hit.end
    tail = text[cursor:end]
    if tail:
        words.append(_simplify(tail, intensity))
    residue.append(tail)
    bare = _clean("".join(residue))
    refused = "refusal" in roles
    has_fact = (any(h.rule["role"] == "custom" and h.rule["plainReplacement"].strip() for h in hits)
                or bool(_ALNUM.search(bare) and (not hits or any(
                    part.lower() not in _EMPTY_PARTS for part in _SPLIT_PADDING.split(bare)))))
    if not has_fact and not refused:
        if intensity == "gentle" and hits and (phrase := _gentle(topic_rule or hits[0].rule)):
            return _Record(phrase + "。", paragraph, padding=True)
        return None
    body = _clean("".join(words))
    if hits:
        body = _LEADING_JOIN.sub("", body)
    body, side = _comparison(body, roles)
    return _Record(_finish(body, ending), paragraph, side, has_fact and not refused, refused) if body else None


def _records(text, hits, intensity):
    records, seen = [], set()
    for sentence in _sentences(text, hits):
        record = _render(text, sentence, intensity)
        if not record or ((record.padding or intensity == "ruthless") and record.text in seen):
            continue
        seen.add(record.text)
        if records and records[-1].side == "first" and record.side == "second":
            last = records[-1]
            last.text = _join_sides(last.text.rstrip("。！？.!?"), record.text)
            last.side = "paired"
        else:
            records.append(record)
    return records


def _notes(hits, text):
    examples = {}
    for hit in hits:
        key = (hit.rule["category"], hit.rule["subtext"])
        before = examples.get(key)
        if not before or hit.end - hit.start > before.end - before.start:
            examples[key] = hit
    ranked = sorted(examples.values(), key=lambda h: (-h.rule["severity"], h.start))
    representatives = {}
    for hit in ranked:
        representatives.setdefault(hit.rule["category"], hit)
    chosen = {h.start: h for h in (*representatives.values(), *ranked)}
    return [{"category": h.rule["category"], "label": CATEGORY_BY_ID[h.rule["category"]]["label"],
             "originalSnippet": text[h.start:h.end], "plainMeaning": h.rule["subtext"]}
            for h in list(chosen.values())[:8]]


def _empty_meaning(hits, text):
    categories = {h.rule["category"] for h in hits}
    if any(h.rule["role"] == "refusal" for h in hits):
        return "这事我帮不了，也不替你担责。" if "disclaimer" in categories else "这事我帮不了。"
    if "refusal" in categories:
        return "只讲了原则和态度，没给出具体办法。"
    if "bothsides" in categories:
        return "还没给出明确选择，只说要看具体情况。"
    if any(h.rule["role"] == "service" for h in hits):
        return "对方表了态，没给具体处理办法或期限。"
    if "disclaimer" in categories:
        return "这段话只提醒你自行判断，没给具体建议。"
    if "flattery" in categories:
        return "只有客套话，还没给出具体答复。"
    if hits:
        return "铺垫说了不少，没给出具体办法。"
    return "原文没有可提取的要点。" if _ALNUM.search(text) else "原文只有符号，没有可提取的要点。"


def _paragraphs(records):
    groups = []
    previous = None
    for record in records:
        if record.paragraph != previous:
            groups.append([])
        groups[-1].append(record.text)
        previous = record.paragraph
    return "\n\n".join("".join(lines) for lines in groups)


def _sharp(hits, intensity):
    strongest = {}
    for hit in hits:
        rule, category = hit.rule, hit.rule["category"]
        if rule["role"] != "custom" and (category not in strongest or rule["severity"] > strongest[category]["severity"]):
            strongest[category] = rule
    ranked = sorted(strongest.values(), key=lambda r: -r["severity"])
    phrases = [r["sharpReplacement"] for r in ranked[:2 if intensity == "standard" else 1] if r["sharpReplacement"]]
    return "；".join(phrases) + "。" if phrases else ""


_INFO = _compile(r"先|别|不要|不得|否则|如果|一旦|每[天周月]|记得|直接|试试|记录|去医院|没定|截止|交稿|before|check|try", re.I)
_QUANTITY = _compile(r"[0-9]|两[天周月]|几个月|周[一二三四五六日]")
_CLAUSES = _compile(r"[，；。]|,\s+")


def _information(text):
    return 3 * bool(_INFO.search(text)) + bool(_QUANTITY.search(text))


def _shorten(text, limit):
    if len(text) <= limit:
        return text
    clauses = [c.strip() for c in _CLAUSES.split(text.rstrip("。！？.!?")) if c.strip()]
    if len(clauses) > 1:
        best = max((c for c in clauses if len(c) < limit), key=_information, default="")
        if best:
            condition = next((i for i, c in enumerate(clauses) if c.startswith(("如果", "若", "除非", "当", "只有", "仅当"))), None)
            if condition is None:
                label = "原文要点：" if text.startswith("原文要点：") and not best.startswith("原文要点：") else ""
                return label + best + "。"
            if condition + 1 < len(clauses):
                premise, consequence = clauses[condition:condition + 2]
                room = limit - len(consequence) - 3
                if room >= 6:
                    compact = premise if len(premise) <= room else premise[:2] + "…" + premise[-(room - 3):]
                    return compact + "，" + consequence + "。"
    return text[:limit - 1].rstrip() + "…"


def _rank(records):
    facts, seen = [], set()
    for index, record in enumerate(records):
        if not record.fact:
            continue
        key = "".join(record.text.rstrip("。！？.!?").split())
        if key not in seen:
            seen.add(key)
            score = min(2, len(key) / 12) + _information(key) + (record.side == "paired")
            facts.append((score, index, record))
    return sorted(facts, key=lambda f: (-f[0], f[1]))


def _briefest(facts, fallback):
    if not facts:
        return _shorten(fallback, 60)
    _, index, best = facts[0]
    for _, other_index, other in facts[1:]:
        if other.paragraph == best.paragraph and abs(other_index - index) == 1:
            if len(best.text) + len(other.text) <= 58:
                first, second = (best, other) if index < other_index else (other, best)
                return first.text.rstrip("。！？.!?") + "，" + second.text
            break
    return _shorten(best.text, 60)


def _highlights(text, hits):
    return [
        {"start": h.start, "end": h.end, "text": text[h.start:h.end], "ruleId": h.rule["id"],
         "category": h.rule["category"], "label": CATEGORY_BY_ID[h.rule["category"]]["label"],
         "severity": h.rule["severity"], "action": h.rule["action"], "subtext": h.rule["subtext"]}
        for h in hits
    ]


def dragon_evidence(translated_text, custom_rules=None, *, previous_highlights=()):
    """在最终龙语译文上定位逐字证据，供规则、模型和历史报告共用。"""
    rules = validate_custom_rules(custom_rules)["rules"]
    if custom_rules is None:
        # 单独解析模型回复时，旧调用方可能只传规则译稿。用曾命中的字面词在新译文中重新定位。
        observed = {(h["ruleId"], h["text"]): h for h in previous_highlights if h["ruleId"].startswith("custom-")}
        for (rule_id, word), hit in observed.items():
            rules.append(dict(hit, id=rule_id, regex=_compile(re.escape(word))))
    hits = _find_matches(translated_text, rules, extended=True)
    return _highlights(translated_text, hits), _notes(hits, translated_text)


def _auto_direction(original, highlights):
    metrics = calculate_metrics(original, "", highlights, automatic=True)
    typical = any((h["category"] == "flattery" and h["severity"] >= 2) or
                  h["ruleId"] in ("case-by-case", "en-balance", "more-questions", "courteous-opening", "courteous-closing") or
                  (h["category"] in ("refusal", "disclaimer", "bothsides") and h["severity"] >= 3)
                  for h in highlights)
    # 文本很短时，一处轻度礼貌用语也可能占很大比例。
    concentrated = metrics["dragonScore"] >= 22 and any(h["severity"] >= 2 for h in highlights)
    if concentrated or len(highlights) >= 2 or typical:
        label = max(highlights, key=lambda h: h["severity"])["label"]
        return "to_plain", f"原文命中{len(highlights)}处防御措辞，含{label}，判为龙语。"
    return "to_dragon", "原文表达直白，防御措辞较少，判为人话。"


_GENERIC_TRADEOFF = _compile(r"(?:[，。；、\s]|但|又|也|都|两者|二者|各自|它们|有|具备|存在|一定的?|各有|"
                             r"优势|劣势|优点|缺点|好处|不足|局限|挑战|道理|利弊)+")


def _plain_style(original, hits, facts):
    service = sum(h.rule["role"] == "service" for h in hits)
    padding = sum(h.rule["category"] in ("bothsides", "bureaucracy") for h in hits)
    concrete = any((_INFO.search(r.text) and "没定" not in r.text) or _QUANTITY.search(r.text) for _, _, r in facts)
    empty_tradeoff = padding and all(_GENERIC_TRADEOFF.fullmatch(r.text) for _, _, r in facts)
    if (service >= 2 and len(facts) <= 2 and not concrete) or empty_tradeoff:
        return "sharp", "公关表态或反复权衡占主导，采用锐评嘴替。"
    if count_characters(original) >= 260 and len(facts) >= 3:
        return "tldr", "原文达到260字，含至少三个独立要点，采用极简要点。"
    return "plain", "直接保留具体信息，采用直白人话。"


def _translate_plain(result, hits, records, facts):
    original, style, intensity = result["originalText"], result["style"], result["aggressiveness"]
    specific = next((r.text for r in records if r.refused and r.text != "这事我帮不了。"), "")
    fallback = specific or _empty_meaning(hits, original)
    picked = sorted(facts[:5], key=lambda f: f[1])
    result["keyPoints"] = list(dict.fromkeys(_shorten(r.text, 120) for _, _, r in picked)) or [_NO_POINTS if hits else fallback]
    result["oneLiner"] = _briefest(facts, fallback)

    if style == "tldr":
        refused = any(r.refused for r in records)
        top = sorted(facts[:2 if refused else 3], key=lambda f: f[1])
        points = [_shorten(r.text, 64) for _, _, r in top]
        if refused:
            conclusion = fallback if len(fallback) <= 64 else "这事我帮不了。"
            points.insert(0, conclusion)
            result["oneLiner"] = conclusion
            result["keyPoints"] = points.copy() if top else [conclusion, _NO_POINTS]
        result["translatedText"] = "\n".join("- " + p for p in (points or [_shorten(fallback, 64)]))
    else:
        body = _paragraphs(records)
        if not facts and (not body or intensity != "gentle"):
            body = fallback if hits else original.strip()
        comment = ""
        if style == "sharp":
            comment = _sharp(hits, intensity)
            if not comment and any(r.side == "paired" for r in records):
                comment = "两边的账都摆出来了。"
        result["translatedText"] = "\n\n".join(filter(None, (comment, body or fallback)))


def analyze_and_translate(input_text, style="plain", aggressiveness="standard", custom_rules=None, direction="to_plain"):
    original = input_text if isinstance(input_text, str) else ""
    direction = direction if direction in DIRECTIONS else "to_plain"
    style = style if style in STYLES else "plain"
    intensity = aggressiveness if aggressiveness in INTENSITIES else "standard"
    validated = validate_custom_rules(custom_rules)
    scene = detect_scene(original)
    result = {
        "originalText": original, "translatedText": "", "engine": "local", "aggressiveness": intensity,
        "requestedDirection": direction, "requestedStyle": style, "detectedScene": scene,
        "detectedSceneLabel": SCENE_NAMES[scene], "oneLiner": "", "keyPoints": [], "decodedNotes": [],
        "highlights": [], "warnings": validated["warnings"],
    }
    rules = validated["rules"]
    hits = _find_matches(original, rules, extended=direction == "auto" or style == "auto") if direction != "to_dragon" else []
    marks = _highlights(original, hits)
    reasons = []
    if direction == "auto":
        direction, why = _auto_direction(original, marks)
        reasons.append(why)
    reverse = direction == "to_dragon"
    # 反向的核心事实来自未经润色的原话。润色模板和新加的免责不会进入摘要。
    records = _records(original, [] if reverse else [h for h in hits if h.rule["role"] != "evidence"], intensity)
    facts = _rank(records)
    if style == "auto":
        style, why = reverse_style(original, scene) if reverse else _plain_style(original, hits, facts)
        reasons.append(why)
    result.update(direction=direction, style=style, highlightTarget="translated" if reverse else "original",
                  autoReason="".join(reasons) or "使用指定的方向和风格。")
    if not original.strip():
        result["warnings"].append("请输入要翻译的文字。")
    elif reverse:
        draft = compose_dragon(original, style, intensity, scene, rules)
        hits = _find_matches(draft, rules, extended=True)
        result.update(translatedText=draft, oneLiner=_briefest(facts, original.strip()),
                      keyPoints=[_shorten(r.text, 120) for _, _, r in sorted(facts[:5], key=lambda f: f[1])]
                      or [original.strip()], highlights=_highlights(draft, hits), decodedNotes=_notes(hits, draft))
    else:
        result.update(highlights=marks, decodedNotes=_notes(hits, original))
        _translate_plain(result, hits, records, facts)
    result["metrics"] = report_metrics(result)
    return result
