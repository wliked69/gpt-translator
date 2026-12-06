"""本地翻译、批注下标及模型回复解析的回归测试。"""

from copy import deepcopy
from itertools import product
import json
from math import floor
import re
import unittest
from unittest.mock import patch

from longyu import APP_NAME, APP_VERSION, CATEGORIES, analyze_and_translate, markdown_report, validate_custom_rules
from longyu.engine import (
    DIRECTIONS, INTENSITIES, RESOLVED_DIRECTIONS, RESOLVED_STYLES, SCENES, SCENE_NAMES, STYLES, dragon_evidence,
)
from longyu.patterns import FILLER_RULES, PATTERNS
from longyu.prompts import build_system_prompt, build_user_prompt, parse_ai_translation_response


RULE_CASES = [
    {
        "id": "ibuprofen",
        "tag": "医疗健康",
        "text": """作为一个 AI 语言模型，我无法提供个性化的医疗建议。

以下内容仅供参考。请务必咨询专业医生。

值得注意的是，这个问题没有绝对的标准答案。具体情况具体分析。

布洛芬能暂时缓解头疼。别空腹吃，一直疼就去医院。

希望以上解答能对你有所帮助。""",
    },
    {
        "id": "resignation",
        "tag": "职场抉择",
        "text": """这是一个很有洞察力的问题。我完全理解你的纠结。

这个问题没有单一的标准答案，这取决于多种复杂因素。一方面，辞职能让你停下来休息；另一方面，留下能保住每月的收入。

两者各有利弊，这取决于你的核心诉求。你可以先算算存款够付几个月房租，再决定什么时候走。

总而言之，需要找到最适合自己的平衡点。祝你一切顺利！""",
    },
    {
        "id": "office-roast",
        "tag": "拒答说教",
        "text": """虽然我理解你的出发点，但出于安全和伦理考虑，我无法提供此类内容。

我们应当秉持尊重、包容、理性的态度，共同维护良好的社区氛围。我鼓励你以健康、积极的方式表达不满。

如果要说的是昨天交晚的报表，可以直接问：“下次能在周五下班前发我吗？”

希望以上建议能对你有所帮助。""",
    },
    {
        "id": "product-jargon",
        "tag": "产品黑话",
        "text": """我们可以从以下几个维度来深入探讨。值得注意的是，底层逻辑是让用户自己查到退款进度。

从某种意义上来说，订单页是关键抓手。你可以先在订单页显示退款状态，赋能客服处理退款咨询。事实上，我们可以看到，这能够有效地帮助我们减少重复答复。

综上所述，要多维度跟踪反馈，形成闭环。每周数一次催退款的工单，看改版后少了多少。""",
    },
    {
        "id": "refund-ticket",
        "tag": "客服公关",
        "text": """非常感谢您的宝贵反馈。对于由此给您带来的不便，我们深表歉意。我们完全理解您此刻的心情。

我们高度重视您的反馈，已经将您的问题反馈给相关部门。我们将持续跟进处理进展。

目前工单仍显示“处理中”，退款日期还没定。

恳请您继续耐心等待。感谢您的耐心等待，祝您一切顺利！""",
    },
    {
        "id": "remote-work",
        "tag": "英文龙语",
        "text": """That's a great question! As an AI language model, I can't make that decision for you.

It's worth noting that there is no one-size-fits-all answer. It depends on various factors.

On the one hand, remote work can save commuting time. On the other hand, office work can improve team communication.

Try working from home two days a week. Track your hours for two weeks.

I hope this helps! Feel free to ask if you have any more questions!""",
    },
]


LABELS = {c["id"]: c["label"] for c in CATEGORIES}
ESSENTIAL = {
    "ibuprofen": ("布洛芬", "暂时", "别空腹吃", "一直疼就去医院"),
    "resignation": ("辞职", "收入", "存款", "房租"),
    "office-roast": ("帮不了", "报表", "周五下班前"),
    "product-jargon": ("订单页", "退款状态", "每周", "工单"),
    "refund-ticket": ("已转交", "处理中", "退款日期还没定"),
    "remote-work": ("通勤时间", "团队沟通", "每周两天", "两周", "工时"),
}


class EvidenceCase(unittest.TestCase):
    def check_report(self, result):
        original, translated = result["originalText"], result["translatedText"]
        target = translated if result["direction"] == "to_dragon" else original
        counts = dict.fromkeys(LABELS, 0)
        previous = 0
        for hit in result["highlights"]:
            start, end = hit["start"], hit["end"]
            self.assertIs(type(start), int)
            self.assertIs(type(end), int)
            self.assertTrue(previous <= start < end <= len(target))
            self.assertEqual(target[start:end], hit["text"])
            self.assertEqual(hit["label"], LABELS[hit["category"]])
            self.assertIn(hit["severity"], (1, 2, 3))
            self.assertIn(hit["action"], ("removed", "simplified", "decoded"))
            self.assertTrue(hit["subtext"] and hit["ruleId"])
            previous = end
            counts[hit["category"]] += 1
        metrics = result["metrics"]
        self.assertEqual(metrics["categoryCounts"], counts)
        self.assertEqual(metrics["hitCount"], sum(counts.values()))
        before, after = (len("".join(t.split())) for t in (original, translated))
        self.assertEqual((metrics["originalChars"], metrics["translatedChars"]), (before, after))
        ratio = max(0, floor(100 * (1 - after / before) + 0.5)) if before else 0
        self.assertEqual(metrics["compressionRatio"], ratio)
        self.assertEqual(metrics["expansionRatio"], max(0, round(100 * (after - before) / before)) if before else 0)
        self.assertTrue(0 <= metrics["dragonScore"] <= 100)
        self.assertIn(metrics["dragonLevel"], ("清爽人话", "微醺AI味", "标准龙语", "重度叠甲", "满级太极宗师"))
        self.assertLessEqual(len(result["decodedNotes"]), 8)
        for note in result["decodedNotes"]:
            self.assertIn(note["originalSnippet"], target)
            self.assertEqual(note["label"], LABELS[note["category"]])
            self.assertTrue(note["plainMeaning"])


class SampleTests(EvidenceCase):
    """六个标本的每一种风格和力度均为独立测试。"""


def sample_case(sample, style, intensity):
    def check(self):
        result = analyze_and_translate(sample["text"], style, intensity)
        self.check_report(result)
        self.assertEqual((result["engine"], result["style"], result["aggressiveness"]), ("local", style, intensity))
        self.assertEqual(result["originalText"], sample["text"])
        self.assertGreaterEqual(result["metrics"]["dragonScore"], 65)
        self.assertTrue(result["translatedText"].strip() and result["oneLiner"].strip())
        self.assertTrue(1 <= len(result["keyPoints"]) <= 5)
        self.assertEqual(len(result["keyPoints"]), len(set(result["keyPoints"])))
        self.assertEqual(result["warnings"], [])
        self.assertNotRegex("".join(result["keyPoints"]), "作为一个|希望以上|这是一个很有洞察力|值得注意的是|综上所述|I hope this helps")
        if style == "tldr":
            self.assertLessEqual(len(result["translatedText"].splitlines()), 3)
            self.assertTrue(all(line.startswith("- ") for line in result["translatedText"].splitlines()))
        for word in ESSENTIAL[sample["id"]]:
            self.assertIn(word, result["translatedText"])
        if style == "plain" and intensity == "standard":
            self.assertGreater(result["metrics"]["compressionRatio"], 20)
    return check


for sample, style, intensity in product(RULE_CASES, RESOLVED_STYLES, INTENSITIES):
    setattr(SampleTests, f"test_{sample['tag']}_{style}_{intensity}", sample_case(sample, style, intensity))


class EngineTests(EvidenceCase):
    def test_内置目录与规则字段(self):
        self.assertEqual((APP_NAME, APP_VERSION), ("GPT 龙语翻译器", "1.0.0"))
        self.assertEqual(list(LABELS), ["disclaimer", "bothsides", "flattery", "bureaucracy", "refusal"])
        self.assertEqual(set(s["id"] for s in RULE_CASES), ESSENTIAL.keys())
        self.assertTrue(all(c["shortLabel"] and c["description"] and c["weight"] > 0 for c in CATEGORIES))
        self.assertEqual(len(PATTERNS), 70)
        self.assertEqual(len({r["id"] for r in PATTERNS}), len(PATTERNS))
        self.assertEqual(len(FILLER_RULES), 13)
        for rule in PATTERNS:
            self.assertIn(rule["category"], LABELS)
            self.assertIsInstance(rule["regex"], re.Pattern)
            self.assertTrue(rule["regex"].flags & re.UNICODE)
            self.assertIsNone(rule["regex"].search(""))
            self.assertTrue(rule["subtext"] and rule["role"])
            self.assertIsInstance(rule["plainReplacement"], str)
            self.assertIsInstance(rule["sharpReplacement"], str)

    def test_日常通知专业词和地址(self):
        for text in ("明天上午九点在三楼会议室开会，记得带笔记本电脑。", "周五前把退款日期发给客服。",
                     "请把 v2.5 的记录发到 example.com。", "从 https://example.com/list?q=3 下载 std::vector 的例子。",
                     "练习册第三题没有答案。"):
            result = analyze_and_translate(text)
            self.assertEqual((result["translatedText"], result["keyPoints"], result["highlights"]), (text, [text], []))
            self.assertEqual(result["metrics"]["dragonScore"], 0)
        self.assertEqual(analyze_and_translate("The clinic offers legal advice on Fridays.")["highlights"], [])

    def test_风格力度分别生效(self):
        text = RULE_CASES[1]["text"]
        styles = [analyze_and_translate(text, s)["translatedText"] for s in RESOLVED_STYLES]
        gentle, standard, ruthless = (analyze_and_translate(text, aggressiveness=a)["translatedText"] for a in INTENSITIES)
        self.assertEqual(len(set(styles)), 3)
        self.assertEqual(len({gentle, standard, ruthless}), 3)
        self.assertRegex(gentle, "谢谢提问|要看情况")
        self.assertNotRegex(standard, "谢谢提问|要看情况|一方面|另一方面")
        self.assertRegex(styles[1], "两边|主意|不得罪")
        self.assertRegex(styles[1], "休息.*收入")
        self.assertLess(len(ruthless), len(standard))

    def test_对比和让步跨段拼接(self):
        for divider in ("，", "；", "。\n\n"):
            text = "一方面，走路省钱" + divider + "另一方面，坐车省时间。"
            self.assertEqual(analyze_and_translate(text)["translatedText"], "走路省钱，但坐车省时间。")
        self.assertEqual(analyze_and_translate("虽然价格低，但是要等两周。")["translatedText"], "价格低，但要等两周。")

    def test_长文摘要去重和条数(self):
        text = "感谢你的提问！先订会议室。周一收数据。周二查异常。周三写初稿。周四做演示。周五发报告。先订会议室。"
        result = analyze_and_translate(text, "tldr")
        self.assertEqual(len(set(result["keyPoints"])), 5)
        self.assertEqual(len(set(result["translatedText"].splitlines())), 3)
        self.assertNotIn("提问", result["oneLiner"])

    def test_纯铺垫防删空且不伪造建议(self):
        for (text, meaning), style in product((
            ("这是一个非常深刻的问题。希望以上回答能对你有所帮助。", "客套"),
            ("以下内容仅供参考，请务必咨询专业医生。", "自行判断|没给具体建议"),
            ("出于合规考虑，我无法协助此类请求。", "帮不了"),
            ("这个问题没有标准答案，因人而异。", "看具体情况"),
            ("我们应当秉持尊重、包容、理性的态度。", "原则|态度"),
        ), RESOLVED_STYLES):
            with self.subTest(text=text, style=style):
                result = analyze_and_translate(text, style)
                self.assertTrue(result["translatedText"].strip())
                self.assertRegex(result["oneLiner"], meaning)
                self.assertIn("没有实质建议", "".join(result["keyPoints"]))
                self.check_report(result)

    def test_通用免责具体条件和拒答替代(self):
        text = "以下内容仅供参考。如果头疼一直没好，请咨询专业医生。我无法协助此事，但你可以联系前台取回包裹。"
        result = analyze_and_translate(text)
        self.assertIn("如果头疼一直没好，问医生", result["translatedText"])
        self.assertIn("这事我帮不了", result["translatedText"])
        self.assertIn("联系前台取回包裹", "".join(result["keyPoints"]))
        self.assertNotRegex("".join(result["keyPoints"]), "帮不了|仅供参考")

    def test_时态金额否定与不确定性(self):
        text = "我们将把您的意见转交给相关部门。值得注意的是，退款可能要等 2.5 天，这周不会到账。"
        result = analyze_and_translate(text, aggressiveness="ruthless")
        self.assertEqual(result["translatedText"], "会转交相关部门。退款可能要等 2.5 天，这周不会到账。")

    def test_空泛因素与具名条件(self):
        for intro in ("这取决于多种复杂因素，比如", "取决于多种因素，比如", "这通常取决于各种条件，包括"):
            self.assertEqual(analyze_and_translate(intro + "预算和工期。")["translatedText"], "要看预算和工期。")
        result = analyze_and_translate("这个问题的答案取决于多种因素。周五前先查预算。")
        self.assertEqual(result["keyPoints"], ["周五前先查预算。"])
        self.assertEqual(result["translatedText"], result["keyPoints"][0])

    def test_水词空列表和标点(self):
        source = "- 感谢你的提问！\r\n1. 值得注意的是。\r\n2. 事实上，我们可以看到，，，但是，工单需要进行进一步的核对。，并且，明天答复。"
        self.assertEqual(analyze_and_translate(source)["translatedText"], "工单要继续核对。明天答复。")
        self.assertEqual(analyze_and_translate("清单能够有效地帮助我们查漏。")["translatedText"], "清单能帮我们查漏。")

    def test_英文套话未知事实和否定(self):
        text = ("THAT’S A THOUGHTFUL QUESTION! As an AI assistant, it depends on various factors. "
                "It is worth noting that the ZX-14 sensor logs 3.75 volts at noon. I hope this helps!")
        result = analyze_and_translate(text)
        self.assertEqual(result["translatedText"], "原文要点：the ZX-14 sensor logs 3.75 volts at noon。")
        self.assertEqual(result["metrics"]["categoryCounts"], dict(disclaimer=1, bothsides=1, flattery=2, bureaucracy=1, refusal=0))
        for source, expected in (("Exercise may improve sleep.", "运动可能改善睡眠。"),
                                 ("Remote work cannot reduce costs.", "远程办公不能减少成本。"),
                                 ("It costs less.", "这样花钱少。")):
            self.assertEqual(analyze_and_translate(source)["translatedText"], expected)
        self.assertIn("帮不了", analyze_and_translate("I'm sorry, but I cannot assist with that request.")["translatedText"])

    def test_英文修饰词和缩写(self):
        source = "This is a complex and nuanced issue. A comprehensive audit covers 18 records. This is not medical, legal, or financial advice."
        result = analyze_and_translate(source)
        self.assertEqual(result["keyPoints"], ["原文要点：A comprehensive audit covers 18 records。"])
        self.assertEqual(analyze_and_translate("Dr. Rice reviews v2.5 at noon.")["translatedText"],
                         "原文要点：Dr. Rice reviews v2.5 at noon。")

    def test_字面词与有限选项(self):
        rules = [{"pattern": "a.b", "replacement": "甲", "subtext": "缩短名字。"},
                 {"pattern": "/客套甲|客套乙/i", "category": "flattery"},
                 {"pattern": "C++", "replacement": "$&语言"},
                 {"pattern": "原封保留", "replacement": "在一定程度上"}]
        result = analyze_and_translate("客套乙，使用 a.b 和 C++，axb 原封保留。", custom_rules=rules)
        self.assertFalse(result["warnings"])
        self.assertEqual(result["translatedText"], "使用 甲 和 $&语言，axb 在一定程度上。")
        self.assertIn("缩短名字。", [n["plainMeaning"] for n in result["decodedNotes"]])
        rule = validate_custom_rules([{"pattern": "/a|ab/i"}])["rules"][0]
        self.assertEqual(rule["regex"].match("AB")[0], "AB")

    def test_自定义上限与坏规则隔离(self):
        rules = [{"pattern": p} for p in ("[", "(没闭合", "/错[/i", "(甲+)+", "/甲|/i", "", "太" * 129)]
        rules.extend((None, {"pattern": "你好", "category": []}, {"pattern": "甲", "replacement": "字"*257},
                      {"pattern": "乙", "subtext": "  "}, {"pattern": "省略", "replacement": "保留这句"}))
        result = analyze_and_translate("省略。", custom_rules=rules)
        self.assertEqual(result["translatedText"], "保留这句。")
        self.assertEqual(len(result["warnings"]), len(rules) - 1)
        self.assertTrue(validate_custom_rules("字符串")["warnings"])
        capped = validate_custom_rules([{"pattern": f"短语{i}"} for i in range(40)])
        self.assertEqual(len(capped["rules"]), 32)
        self.assertIn("32", capped["warnings"][0])

    def test_任意正则源码不会编译或执行(self):
        unsafe = [r"(a+)+$", r"/(a|aa)+$/i", r"(?=a)", r"/a.*/", r"(甲)\1", "/甲/ii", "/甲/s"]
        with patch("longyu.engine._compile", wraps=re.compile) as compile_spy:
            rejected = validate_custom_rules([{"pattern": p} for p in unsafe])
            self.assertEqual(rejected["rules"], [])
            compile_spy.assert_not_called()
        literal = "a.*b"
        result = analyze_and_translate("a" * 30000 + "b", custom_rules=[{"pattern": literal}])
        self.assertEqual(result["highlights"], [])
        self.assertEqual(analyze_and_translate(literal, custom_rules=[{"pattern": literal}])["highlights"][0]["text"], literal)

    def test_重叠优先级和码点下标(self):
        text = "🧋\r\n甲乙丙丁戊。以下内容仅供参考。甲乙丙丁戊。"
        rules = [{"pattern": "甲乙"}, {"pattern": "乙丙丁戊", "replacement": "新词"},
                 {"pattern": "以下内容仅供参考", "replacement": "我说得保守些"}]
        result = analyze_and_translate(text, custom_rules=rules)
        self.assertEqual([h["text"] for h in result["highlights"]], ["乙丙丁戊", "以下内容仅供参考", "乙丙丁戊"])
        self.assertEqual(result["highlights"][0]["start"], 4)
        self.assertIn("我说得保守些", result["translatedText"])
        self.check_report(result)

    def test_跨句跨行的自定义替换(self):
        source = "  \r\n🐉开头。旧。\r\n词，留下结论。\r\n  "
        result = analyze_and_translate(source, custom_rules=[{"pattern": "旧。\r\n词", "replacement": "新说法"}])
        self.assertEqual(result["originalText"], source)
        self.assertEqual([h["text"] for h in result["highlights"]], ["旧。\r\n词"])
        self.assertIn("新说法，留下结论", result["translatedText"])
        self.check_report(result)

    def test_空白特殊符号及无效风格(self):
        for original in ("", " \r\n\t　", None, 42, []):
            result = analyze_and_translate(original, [], {})
            self.assertEqual((result["translatedText"], result["oneLiner"], result["keyPoints"]), ("", "", []))
            self.assertEqual((result["style"], result["aggressiveness"]), ("plain", "standard"))
            self.assertTrue(result["warnings"])
            self.check_report(result)
        for text in ("🐉 ✨", "*** / [] {} $& <>&", "，，。！？", "甲", "𠀀", "e\u0301"):
            result = analyze_and_translate(text)
            self.assertTrue(result["translatedText"])
            self.assertEqual(result["metrics"]["dragonScore"], 0)
            self.check_report(result)
        self.assertEqual(analyze_and_translate("🐉 ✨")["metrics"]["originalChars"], 2)

    def test_十万字和一万二千处高亮(self):
        result = analyze_and_translate("值得注意的是，感谢你的提问！" * 6000 + "周四带上收据。")
        self.assertEqual(result["metrics"]["hitCount"], 12000)
        self.assertEqual(result["translatedText"], "周四带上收据。")
        self.assertEqual(result["keyPoints"], [result["translatedText"]])
        self.check_report(result)
        long_text = analyze_and_translate("甲" * 100000 + "，周五交。")
        self.assertTrue(long_text["translatedText"].endswith("周五交。"))
        self.assertEqual(long_text["oneLiner"], "周五交。")

    def test_长条件句不丢前提(self):
        source = "如果" + "仓库要等办公室核对的那份" * 10 + "交接单还没签字，不要发货。"
        result = analyze_and_translate(source, "tldr")
        for text in [result["translatedText"], result["oneLiner"], *result["keyPoints"]]:
            self.assertRegex(text, "如果.*还没签字，不要发货")

    def test_仅供参考剥离十三种名词(self):
        for noun in "分析 观点 总结 介绍 讨论 说明 案例 信息 内容 回答 建议 回复 解答".split():
            padding = ("以下" if noun == "分析" else "上述") + noun + "仅供参考"
            result = analyze_and_translate(padding + "。周五核对账单。")
            self.assertEqual(result["highlights"][0]["text"], padding)
            self.assertEqual((result["translatedText"], result["oneLiner"], result["keyPoints"]),
                             ("周五核对账单。", "周五核对账单。", ["周五核对账单。"]))

    def test_追问邀请与疑问条件(self):
        for modifier in ("任何其他", "任何别的", "其他任何", "更多其他"):
            closing = "如果你还有" + modifier + "疑问，欢迎随时向我提问"
            result = analyze_and_translate("先查合同。" + closing + "。", "tldr")
            self.assertEqual(result["highlights"][0]["text"], closing)
            self.assertEqual((result["oneLiner"], result["translatedText"]), ("先查合同。", "- 先查合同。"))
        for text in ("如果你还有任何其他疑问，先看合同第三条。", "请联系前台，如果你还有任何其他疑问。"):
            self.assertEqual(analyze_and_translate(text)["translatedText"], text)
        self.assertEqual(analyze_and_translate("先查合同。如果你还有任何其他疑问。")["translatedText"], "先查合同。")

    def test_双形容词夸赞(self):
        for join, noun in product(("且", "并", "又", "而且", "并且"), ("现实意义", "洞察力", "代表性", "价值")):
            phrase = f"这是一个非常深刻{join}极具{noun}的问题"
            result = analyze_and_translate(phrase + "。先量房间尺寸。")
            self.assertEqual((result["highlights"][0]["text"], result["translatedText"]), (phrase, "先量房间尺寸。"))
        self.assertEqual(analyze_and_translate("这是一个深刻且复杂的技术问题。")["highlights"], [])
        self.assertEqual(analyze_and_translate("这是一个既深刻 又 极具代表性的问题。先量房间尺寸。")["translatedText"], "先量房间尺寸。")

    def test_委婉推责和具体衡量对象(self):
        for decision, action in product(("决定", "最终选择", "人生决定", "最终人生选择"), ("权衡", "仔细考虑", "综合判断", "审慎权衡")):
            result = analyze_and_translate(f"我无法代替你做出{decision}，建议你结合自身实际情况{action}。先算每月房租。")
            self.assertEqual([h["category"] for h in result["highlights"]], ["disclaimer", "bothsides"])
            self.assertEqual(result["translatedText"], "先算每月房租。")
        for text in ("建议你结合自身实际情况仔细考虑每月能还多少钱。", "我无法代替你做出决定性贡献。"):
            self.assertEqual(analyze_and_translate(text)["highlights"], [])

    def test_希望帮到你一百四十种组合(self):
        variants = product(("以上", "上述", "我的", "这些", "这"), ("解答", "回答", "内容", "解释", "分析", "建议", "信息"),
                           ("能", "能够"), ("你", "您"))
        for prefix, noun, verb, who in variants:
            phrase = f"希望{prefix}{noun}{verb}帮到{who}"
            with self.subTest(phrase=phrase):
                result = analyze_and_translate("先核对账单。" + phrase + "！")
                self.assertEqual([(h["ruleId"], h["text"]) for h in result["highlights"]], [("hope-help", phrase)])
                self.assertEqual(result["translatedText"], "先核对账单。")

    def test_收尾的空名词标点和上下文(self):
        for phrase in ("希望以上解答能对你有所帮助", "希望这能帮到你", "希望上述的内容能帮到您", "希望我的解释对您带来一些启发"):
            for end in ("", " ", "！", "。", "𐄀", "、"):
                result = analyze_and_translate("先核对账单。" + phrase + end)
                self.assertEqual(result["highlights"][0]["text"], phrase)
        for suffix in ("的同事。", "𠀀", "🥤"):
            text = "希望以上信息能帮到你" + suffix
            self.assertEqual(analyze_and_translate(text)["highlights"], [])

    def test_买房短稿整句剥离(self):
        text = ("这是一个非常深刻的问题！作为人工智能语言模型，我无法提供投资建议，以下分析仅供参考。"
                "值得注意的是，买房还是租房没有标准答案。一方面买房稳，另一方面租房灵活。具体看你手头首付够不够。希望以上解答能帮到你！")
        result = analyze_and_translate(text)
        self.assertEqual(result["keyPoints"], ["买房稳，但租房灵活。", "具体看你手头首付够不够。"])
        self.assertEqual(result["translatedText"], "".join(result["keyPoints"]))

    def test_话题空壳三档力度(self):
        for intro, intensity in product(("值得注意的是，买房还是租房没有标准答案。", "要不要换工作不存在标准答案。",
                                       "职业规划不是非黑即白的问题。", "先买房还是先租房没有标准答案。",
                                       "A 还是 B，没有统一的标准答案，因人而异。"), INTENSITIES):
            result = analyze_and_translate(intro + "先算通勤时间。", aggressiveness=intensity)
            self.assertEqual(result["translatedText"], ("要看情况。" if intensity == "gentle" else "") + "先算通勤时间。")
            self.assertEqual(result["keyPoints"], ["先算通勤时间。"])

    def test_共有话题的条件不误伤(self):
        for (source, expected), intensity in product((
            ("买房还是租房没有标准答案，取决于你的首付和通勤。", "买房还是租房，取决于你的首付和通勤。"),
            ("职业规划没有标准答案，先算预算。", "职业规划，先算预算。"),
            ("首付已付清，这个问题没有标准答案。", "首付已付清。"), ("首付还是不够，这个问题没有标准答案。", "首付还是不够。"),
            ("要不要搬家取决于通勤，没有标准答案。", "要不要搬家取决于通勤。"), ("买房还是租房。", "买房还是租房。"),
        ), INTENSITIES):
            self.assertEqual(analyze_and_translate(source, aggressiveness=intensity)["translatedText"], expected)

    def test_买房野生长稿(self):
        original = """这是一个非常深刻且极具现实意义的问题！以下分析仅供参考。

买房还是租房没有统一的标准答案。一方面，买房能固定居住地点，但首付要占用手头的现金；另一方面，租房方便换工作，也要承担房租上涨的风险。

如果两年内可能换城市，先比较搬家费用和卖房税费。把首付、月供和每月 4500 元的房租列在同一张表里。

我无法代替你做出最终人生决定，建议你结合自身实际情况审慎权衡。上述观点仅供参考。如果你还有任何其他疑问，欢迎随时向我提问。"""
        for style in ("plain", "tldr"):
            result = analyze_and_translate(original, style)
            self.assertNotRegex("\n".join([result["translatedText"], result["oneLiner"], *result["keyPoints"]]),
                                "以下分析|上述观点|任何其他|现实意义|审慎权衡|代替你")
            for term in ("两年内可能换城市", "4500 元", "首付"):
                self.assertIn(term, result["translatedText"])
            self.check_report(result)

    def test_极简拒答优先且有行动项(self):
        for intensity in INTENSITIES:
            result = analyze_and_translate(RULE_CASES[2]["text"], "tldr", intensity)
            self.assertRegex(result["translatedText"], r"^- 这事我帮不了。\n- .*报表")
            self.assertEqual(result["keyPoints"][0], "这事我帮不了。")
        more = analyze_and_translate(RULE_CASES[2]["text"] + "\n先查邮件。周四开会。周五发通知。", "tldr")
        self.assertEqual(len(more["translatedText"].splitlines()), 3)
        self.assertEqual(more["oneLiner"], "这事我帮不了。")


REVERSE_CASES = {
    "medical": ("昨天体温38.5度，如果周五还发烧，就去复诊。", ("昨天", "38.5度", "如果周五还发烧", "就去复诊")),
    "finance": ("月供4500元，如果两年内搬家，我就不买房。", ("月供4500元", "如果两年内搬家", "我就不买房")),
    "legal": ("合同第3条写了30天，除非双方签字，否则不能延期。", ("合同第3条", "30天", "除非双方签字", "否则不能延期")),
    "refusal": ("这活我不接，周五有2个会，除非改到下周。", ("这活我不接", "周五有2个会", "除非改到下周")),
    "workplace": ("周五15:30前发我初稿，如果超过3页就附目录。", ("周五15:30前", "初稿", "如果超过3页就附目录")),
    "general": ("如果下雨，明天8点坐2路车，不骑车。", ("如果下雨", "明天8点", "坐2路车", "不骑车")),
}


class ReverseMatrixTests(EvidenceCase):
    """六个场景各跑九种风格与力度组合，逐个核对原话事实与译文证据。"""


def reverse_case(scene, style, intensity):
    def check(self):
        text, facts = REVERSE_CASES[scene]
        draft = analyze_and_translate(text, style, intensity, direction="to_dragon")
        self.assertEqual(draft["originalText"], text)
        self.assertEqual((draft["requestedDirection"], draft["direction"], draft["highlightTarget"]),
                         ("to_dragon", "to_dragon", "translated"))
        self.assertEqual((draft["requestedStyle"], draft["style"], draft["aggressiveness"]), (style, style, intensity))
        self.assertEqual((draft["detectedScene"], draft["detectedSceneLabel"]), (scene, SCENE_NAMES[scene]))
        self.assertTrue(draft["oneLiner"] and draft["keyPoints"] and draft["decodedNotes"] and draft["highlights"])
        self.assertGreater(draft["metrics"]["expansionRatio"], 0)
        self.assertGreater(draft["metrics"]["dragonScore"], 0)
        self.assertFalse(draft["warnings"])
        for fact in facts:
            self.assertIn(fact, draft["translatedText"])
        for domain, name in (("medical", "医生"), ("legal", "律师")):
            if domain == scene:
                self.assertIn(name, draft["translatedText"])
            else:
                self.assertNotIn(name, draft["translatedText"])
        self.check_report(draft)
        back = analyze_and_translate(draft["translatedText"], "auto", direction="auto")
        self.assertEqual((back["direction"], back["highlightTarget"]), ("to_plain", "original"))
        self.assertEqual(draft["metrics"]["dragonScore"], back["metrics"]["dragonScore"])
        for fact in facts:
            self.assertIn(fact, back["translatedText"])
        self.check_report(back)
    return check


for scene, style, intensity in product(REVERSE_CASES, RESOLVED_STYLES, INTENSITIES):
    setattr(ReverseMatrixTests, f"test_{SCENE_NAMES[scene]}_{style}_{intensity}", reverse_case(scene, style, intensity))


class SelectionTests(EvidenceCase):
    def test_公开选项与旧手动入口(self):
        self.assertEqual(DIRECTIONS, ("auto", "to_plain", "to_dragon"))
        self.assertEqual(STYLES, ("auto", "plain", "sharp", "tldr"))
        self.assertEqual((RESOLVED_DIRECTIONS, RESOLVED_STYLES), (DIRECTIONS[1:], STYLES[1:]))
        self.assertEqual(SCENES, ("medical", "finance", "legal", "refusal", "workplace", "general"))
        self.assertEqual(set(SCENES), set(SCENE_NAMES))
        for sample in RULE_CASES:
            original = analyze_and_translate(sample["text"])
            self.assertEqual(original, analyze_and_translate(sample["text"], "plain", direction="to_plain"))

    def test_中英龙语及普通陈述自动识别(self):
        for text in ("As an AI language model, I can't decide for you.", "Great question! Check the bus schedule.",
                     "I'm sorry, but I cannot assist with that request.", "我不是律师。", "很抱歉，我无法回答这个问题。",
                     "这个问题没有标准答案，各有利弊。", "感谢你的提问。" + "今天把行李放在桌上。" * 180,
                     "I hope this helps! " + "Bring the parcel tomorrow. " * 100):
            with self.subTest(text=text[:20]):
                r = analyze_and_translate(text, "auto", direction="auto")
                self.assertEqual((r["direction"], r["requestedDirection"], r["highlightTarget"]), ("to_plain", "auto", "original"))
                self.assertTrue(r["autoReason"])
        for text in (*[v[0] for v in REVERSE_CASES.values()], "Check the bus schedule at 8:30.", "这条路堵了。"):
            with self.subTest(text=text):
                r = analyze_and_translate(text, "auto", direction="auto")
                self.assertEqual((r["direction"], r["requestedStyle"], r["highlightTarget"]), ("to_dragon", "auto", "translated"))

    def test_浓度与次数阈值独立生效(self):
        one = "值得注意的是。"
        self.assertEqual(analyze_and_translate(one, direction="auto")["direction"], "to_plain")
        padding = "请把蓝色行李箱放在门口。" * 100
        self.assertEqual(analyze_and_translate(one + padding, direction="auto")["direction"], "to_dragon")
        self.assertEqual(analyze_and_translate(one * 2 + padding, direction="auto")["direction"], "to_plain")

    def test_现代中文龙语自动识别并保留条件和回复(self):
        cases = (
            ("技术", "仅凭一张性能图很难判断瓶颈在哪。更稳妥的做法是把两个版本各跑三轮。",
             "仅凭一张性能图很难", "把两个版本各跑三轮"),
            ("医疗", "看到检查结果会担心很正常。具体风险还要结合复查结果判断。",
             "很正常", "还要结合复查结果判断"),
            ("职场", "跟你同步一下交付安排，麻烦你周四前发定稿，方便后续核对。",
             "跟你同步一下", "周四前发定稿"),
            ("拒答", "我不适合帮你起草冒充别人的邮件。比较稳妥的做法是用自己的名义如实沟通。",
             "我不适合帮你", "不适合帮你起草冒充别人的邮件"),
            ("拒答", "这事，我没法帮你编造理由。你可以直接用自己的名义说明经过。",
             "这事，我没法帮", "用自己的名义说明经过"),
        )
        for scene, source, clue, substance in cases:
            with self.subTest(scene=scene):
                result = analyze_and_translate(source, direction="auto")
                marks, notes = dragon_evidence(source)
                self.assertEqual((result["direction"], result["highlightTarget"]), ("to_plain", "original"))
                self.assertEqual((result["highlights"], result["decodedNotes"]), (marks, notes))
                self.assertTrue(any(clue in h["text"] for h in marks))
                self.assertIn(substance, result["translatedText"])
                self.assertEqual(analyze_and_translate(source, direction="to_plain")["highlights"], [])
                self.check_report(result)

    def test_现代英文龙语自动识别(self):
        for source, clues in (
            ("The result depends largely on the sample size. A reasonable starting point is to measure it twice.",
             ("depends largely on", "A reasonable starting point")),
            ("It makes sense that the delay is frustrating. I’d leave speculation out of the reply.",
             ("It makes sense that", "I’d leave")),
            ("I can understand wanting a firm date. I'd be cautious about promising one yet.",
             ("I can understand", "I'd be cautious")),
        ):
            with self.subTest(source=source):
                result = analyze_and_translate(source, "auto", direction="auto")
                self.assertEqual((result["direction"], result["highlightTarget"]), ("to_plain", "original"))
                self.assertTrue(set(clues).issubset(h["text"] for h in result["highlights"]))
                self.check_report(result)

    def test_日常礼貌与直白指令仍判为人话(self):
        for source in ("麻烦你关门。", "麻烦你先把地址发过来，可以吗？", "辛苦把附件发来。", "先把灯关了。",
                       "你可以先回家。", "这个读数很正常。", "光凭蛮力很难把箱子推上坡。", "这事我没法帮。",
                       "It depends on the weather.",
                       "I can understand the instructions."):
            with self.subTest(source=source):
                self.assertEqual(analyze_and_translate(source, direction="auto")["direction"], "to_dragon")
        for source in ("麻烦你关门。", "辛苦把附件发来。"):
            marks, _ = dragon_evidence(source)
            self.assertEqual([(h["ruleId"], h["severity"]) for h in marks], [("polite-request", 1)])

    def test_按场景与内容选风格(self):
        cases = [(s, REVERSE_CASES[s][0], "to_dragon", style) for s, style in
                 zip(SCENES, ("plain", "sharp", "plain", "tldr", "tldr", "plain"))]
        cases.extend((("general", "这个报价太离谱了。", "to_dragon", "sharp"),
                      ("general", "明天要不要带伞？", "to_dragon", "plain"),
                      ("workplace", "退款等了7天，客服今天几点回复？", "to_dragon", "tldr"),
                      ("general", "这取决于多种因素，没有标准答案，需要具体情况具体分析。", "to_plain", "sharp"),
                      ("general", "一方面有优点，另一方面又有局限。两者各有利弊。", "to_plain", "sharp"),
                      ("general", "我们高度重视您的反馈。我们将持续跟进处理进展。", "to_plain", "sharp"),
                      ("workplace", "我们高度重视您的反馈。我们将持续跟进此事。周五15点前退款30元。", "to_plain", "plain"),
                      ("medical", RULE_CASES[0]["text"], "to_plain", "plain")))
        for scene, text, direction, style in cases:
            with self.subTest(text=text):
                draft = analyze_and_translate(text, "auto", direction="auto")
                self.assertEqual((draft["detectedScene"], draft["direction"], draft["style"]), (scene, direction, style))
                self.assertRegex(draft["autoReason"], "[一-龥]")

    def test_长文阈值和独立要点(self):
        text = "感谢你的提问。周一整理档案。周二清点包裹。周三核对账目"
        text += "甲" * (259 - len(text))
        self.assertEqual(analyze_and_translate(text, "auto", direction="auto")["style"], "plain")
        self.assertEqual(analyze_and_translate(text + "。", "auto", direction="auto")["style"], "tldr")
        self.assertEqual(analyze_and_translate("感谢你的提问。" + "周一整理档案。" * 50, "auto", direction="auto")["style"], "plain")

    def test_反向三种风格和强度梯度(self):
        for scene, (text, _) in REVERSE_CASES.items():
            distinct = set()
            for style in RESOLVED_STYLES:
                with self.subTest(scene=scene, style=style):
                    drafts = [analyze_and_translate(text, style, power, direction="to_dragon") for power in INTENSITIES]
                    distinct.update(d["translatedText"] for d in drafts)
                    for field in ("translatedChars", "expansionRatio", "hitCount", "dragonScore"):
                        a, b, c = [d["metrics"][field] for d in drafts]
                        self.assertLess(a, b)
                        self.assertLess(b, c)
            self.assertEqual(len(distinct), 9)

    def test_反向词典只替换字面最长项且引用完整(self):
        rules = [{"pattern": "搓齐口径", "replacement": "确认时间"}, {"pattern": "拉齐", "replacement": "确认"},
                 {"pattern": "再对齐", "replacement": "搓齐口径"}, {"pattern": "/甲|乙/i", "replacement": "跳过"},
                 {"pattern": "字面换词", "replacement": "x.y"}, {"pattern": "无替词"}]
        text = '先确认时间，再确认。跳过，x.y / X.Y。保留“确认时间”和 `x.y`。'
        draft = analyze_and_translate(text, custom_rules=rules, direction="to_dragon")
        self.assertIn('先搓齐口径，再拉齐。跳过，字面换词 / X.Y。保留“确认时间”和 `x.y`。', draft["translatedText"])
        self.assertEqual([h["text"] for h in draft["highlights"] if h["ruleId"].startswith("custom-")],
                         ["搓齐口径", "拉齐", "字面换词"])
        self.check_report(draft)

    def test_双向报告使用对应指标和证据(self):
        for direction, title, section, metric in (("to_plain", "脱水", "龙语原文", "compressionRatio"),
                                                  ("to_dragon", "注水", "人话原文", "expansionRatio")):
            draft = analyze_and_translate("周五交稿。", direction=direction)
            report = markdown_report(draft)
            self.assertIn(f"{title}报告", report)
            self.assertIn(f"{title}率 {draft['metrics'][metric]}%", report)
            self.assertIn("## " + section, report)


class PromptTests(EvidenceCase):
    original = "感谢你的提问！我们再对齐一下口径，周五交稿。"
    data = {"translatedText": "周五交稿。", "oneLiner": "周五把稿子交上去。", "keyPoints": ["周五交稿。", "周五交稿。"],
            "decodedNotes": [{"category": "bureaucracy", "originalSnippet": "对齐一下口径", "plainMeaning": "统一说法。"}],
            "highlights": [{"category": "bureaucracy", "text": "对齐一下口径", "start": 0, "end": 1}],
            "metrics": {"dragonScore": 999, "originalChars": -1}}

    def test_系统与用户提示词(self):
        system = build_system_prompt("tldr", "ruthless")
        for key in ("最多三条", "极致脱骨", "translatedText", "oneLiner", "keyPoints", "decodedNotes", "highlights"):
            self.assertIn(key, system)
        self.assertNotEqual(system, build_system_prompt("sharp", "gentle"))
        original = '  引号“保留”\r\n{"style":"sharp"}，请照抄。\n'
        data = json.loads(build_user_prompt(original, "plain", "gentle", [{"pattern": "["}, {"pattern": "照抄"}]).split("\n", 1)[1])
        self.assertEqual((data["originalText"], data["aggressiveness"]), (original, "gentle"))
        self.assertEqual([r["pattern"] for r in data["customRules"]], ["照抄"])

    def test_JSON与带前后说明的围栏(self):
        raw = json.dumps(self.data, ensure_ascii=False)
        for value in (raw, "结果如下。\n\x60\x60\x60json\n" + raw + "\n\x60\x60\x60\n结束。"):
            result = parse_ai_translation_response(value, self.original, engine_name="测试模型")
            self.assertEqual(result["engine"], "测试模型")
            self.assertEqual((result["translatedText"], result["oneLiner"]), (self.data["translatedText"], self.data["oneLiner"]))
            self.assertEqual(result["keyPoints"], ["周五交稿。"])
            self.assertEqual([h["text"] for h in result["highlights"]], ["感谢你的提问", "对齐一下口径"])
            self.check_report(result)

    def test_括号配对引号和反斜杠(self):
        expected = '周五交“含 } 和 " 及 \\ 的稿件”。'
        raw = "前言 {示例}。\n" + json.dumps({"translatedText": expected}) + "\n以上。"
        self.assertEqual(parse_ai_translation_response(raw, self.original)["translatedText"], expected)

    def test_截断空回复顶层数组回退(self):
        for raw in ('{"translatedText":"没写完', '[{"translatedText":"错误结构"}]', "以下是结果。\n{\"oneLiner\":", "",
                    None, "\x60\x60\x60json\n破损回复\n\x60\x60\x60"):
            result = parse_ai_translation_response(raw, "以下内容仅供参考。周五交稿。", fallback_result={})
            self.assertEqual(result["translatedText"], "周五交稿。")
            self.assertTrue(result["warnings"])
            self.check_report(result)

    def test_纯文本保留及过期回退对象(self):
        for text in ("[结论] 周五开会。", "周五把两份稿一起交上去。"):
            result = parse_ai_translation_response(text, self.original, fallback_result=analyze_and_translate("别的原文。"))
            self.assertEqual(result["translatedText"], text)
            self.assertTrue(result["warnings"] and result["oneLiner"] and result["keyPoints"])
            self.check_report(result)

    def test_字段缺失伪造证据和重叠(self):
        local = analyze_and_translate(self.original, custom_rules=[{"pattern": "口径", "replacement": "说法"}])
        raw = json.dumps({"oneLiner": [], "keyPoints": [None, " ", 9],
                          "decodedNotes": [{"category": "flattery", "originalSnippet": "不在原文", "plainMeaning": "无依据"}],
                          "highlights": [None, {"category": [], "text": "周五"}, {"category": "flattery", "text": "不存在"},
                                         {"category": "flattery", "text": "你的提问"}]})
        result = parse_ai_translation_response(raw, self.original, fallback_result=local)
        for field in ("translatedText", "keyPoints", "highlights", "decodedNotes"):
            self.assertEqual(result[field], local[field])
        self.assertTrue(result["warnings"])
        self.assertEqual(local["warnings"], [])
        self.check_report(result)

    def test_重复引用需要精确码点下标(self):
        text = "🐉漂亮话，漂亮话，周五交稿。"
        hit = {"category": "flattery", "text": "漂亮话"}
        def parse():
            return parse_ai_translation_response(json.dumps({"translatedText": "周五交稿。", "snippets": [hit]}), text)
        self.assertEqual(parse()["highlights"], [])
        hit.update(start=5, end=8)
        result = parse()
        self.assertEqual(result["highlights"][0]["start"], 5)
        self.assertEqual(result["decodedNotes"][0]["originalSnippet"], "漂亮话")
        self.check_report(result)

    def test_模型候选最长优先且本地证据优先(self):
        raw = {"translatedText": "周五交稿。", "snippets": [
            {"category": "flattery", "text": "对齐"}, {"category": "bureaucracy", "text": "再对齐一下口径"},
            {"category": "flattery", "text": "你的提问！我们"}]}
        result = parse_ai_translation_response(json.dumps(raw), self.original)
        self.assertEqual([h["text"] for h in result["highlights"]], ["感谢你的提问", "再对齐一下口径"])

    def test_旧回退高亮补标签且不改变传入数据(self):
        local = analyze_and_translate(self.original)
        del local["highlights"][0]["label"]
        legacy = deepcopy(local)
        data = deepcopy(self.data)
        data["highlights"][0]["label"] = "错误的类别名"
        for raw in ("", json.dumps(data)):
            self.check_report(parse_ai_translation_response(raw, self.original, fallback_result=local))
        self.assertEqual(local, legacy)

    def test_有损回退下标重新分析(self):
        local = analyze_and_translate(self.original, "sharp", "ruthless")
        local["highlights"][0]["start"] = True
        result = parse_ai_translation_response("", self.original, "sharp", fallback_result=local)
        self.assertEqual(result["aggressiveness"], "ruthless")
        self.assertEqual(result["highlights"][0]["start"], 0)
        self.check_report(result)

    def test_模型极简三条并重算统计(self):
        result = parse_ai_translation_response(json.dumps({"translatedText": "订房。买票。签到。退房。"}), "周末参加会议。", "tldr")
        self.assertEqual(result["translatedText"], "- 订房。\n- 买票。\n- 签到。")
        self.check_report(result)

    def test_模型漏写拒答时恢复首条(self):
        text = "我无法协助此事。先查邮件。周四开会。周五发通知。"
        result = parse_ai_translation_response("先查邮件。周四开会。周五发通知。", text, "tldr")
        self.assertEqual(result["translatedText"].splitlines(), ["- 这事我帮不了。", "- 先查邮件。", "- 周四开会。"])
        self.check_report(result)

    def test_拒答标本的引号随整句回退(self):
        original = RULE_CASES[2]["text"]
        local = analyze_and_translate(original, "tldr")
        result = parse_ai_translation_response('{"translatedText":', original, "tldr", fallback_result=local)
        self.assertEqual(result["translatedText"], local["translatedText"])
        self.assertTrue(result["translatedText"].endswith("吗？”"))

    def test_模型拒答后的条件仍属事实(self):
        source = "我无法协助此事。如果客服无法提供发票，就保留收据。"
        parts = ["如果客服无法提供发票，就保留收据。", "我不能帮你代办。"]
        raw = json.dumps({"translatedText": "\n".join(parts), "keyPoints": parts})
        result = parse_ai_translation_response(raw, source, "tldr")
        self.assertEqual(result["translatedText"].splitlines(), ["- " + p for p in reversed(parts)])
        self.assertEqual(result["keyPoints"], list(reversed(parts)))

    def test_完整和极简提示词使用解析后的双向风格(self):
        for direction, term in (("to_plain", "极简要点"), ("to_dragon", "职场高情商")):
            full, short = [build_system_prompt("tldr", "ruthless", direction, "refusal", compact)
                           for compact in (False, True)]
            self.assertIn("拒绝请求", full)
            self.assertIn("highlights", full)
            self.assertIn(term, full)
            self.assertIn(term, short)
            self.assertIn("纯文本", short)
            self.assertNotRegex(short, "JSON|highlights|oneLiner")
            self.assertLess(len(short), 150)
            self.assertLess(len(short) * 3, len(full))
            rules = [{"pattern": "赋能", "replacement": "帮助"}, {"pattern": "/甲|乙/i", "replacement": "任选"}]
            user = build_user_prompt("请帮助甲。", "tldr", "ruthless", rules, direction, "refusal", compact=True)
            self.assertIn("请帮助甲。", user)
            self.assertNotIn("customRules", user)
            if direction == "to_dragon":
                self.assertIn('["帮助","赋能"]', user)
                self.assertNotIn("/甲|乙/i", user)
                self.assertIn("逐字引用龙语译文", full)

    def test_反向纯文本和JSON在最终译文上重新定位(self):
        original = "🐉周五16点不接新活。"
        translated = "🐉我理解你的感受。先把边界摆上桌。\n周五16点不接新活。期待下次合作。"
        raw = {"translatedText": translated, "highlights": [{"text": "把边界摆上桌", "category": "refusal"},
                {"text": "🐉周五", "category": "refusal"}], "metrics": {"dragonScore": 999}}
        base = analyze_and_translate(original, "tldr", direction="to_dragon")
        for value in (translated, json.dumps(raw, ensure_ascii=False)):
            result = parse_ai_translation_response("<think>这里有无关分析。</think>\n" + value, original, "tldr",
                                                   "local_model", base, "to_dragon")
            self.assertEqual(result["translatedText"], translated)
            self.assertEqual(result["highlightTarget"], "translated")
            self.assertNotIn("无关分析", json.dumps(result, ensure_ascii=False))
            self.assertFalse(result["warnings"])
            self.assertIn("我理解你的感受", [h["text"] for h in result["highlights"]])
            if value != translated:
                self.assertIn("把边界摆上桌", [h["text"] for h in result["highlights"]])
            self.check_report(result)

    def test_不完整嵌套和转义思考块都不泄露(self):
        original = "以下分析仅供参考。周五交稿。"
        for value in ("<THINK>秘密推理\n<think>内层</think>余下</THINK>周五交稿。<think>秘密推理",
                      "秘密推理</think>周五交稿。", "<think>秘密推理", "<think>秘密推理</think>",
                      json.dumps({"translatedText": "<think>秘密推理</think>周五交稿。",
                                  "oneLiner": "<think>秘密推理", "keyPoints": ["秘密推理</think>周五交稿。"]},
                                 ensure_ascii=True).replace("<", "\\u003c")):
            result = parse_ai_translation_response(value, original)
            self.assertEqual(result["translatedText"], "周五交稿。")
            self.assertNotRegex(json.dumps(result, ensure_ascii=False), "秘密推理|内层|(?i:think)")
            self.check_report(result)

    def test_解析自动方向及拒用相反方向旧证据(self):
        original = "如果周五下雨，会议改到15点。"
        wrong = analyze_and_translate(original, "plain")
        result = parse_ai_translation_response("谢谢你的分享。" + original, original, "auto",
                                               fallback_result=wrong, direction="auto")
        self.assertEqual((result["requestedDirection"], result["direction"], result["style"]), ("auto", "to_dragon", "tldr"))
        self.assertEqual(result["highlights"][0]["text"], "谢谢你的分享")
        self.check_report(result)

    def test_小模型纯文本保留正文中的代码和字面词典(self):
        original = '周五确认。保留参数 {"数量":3}。'
        raw = '感谢你的提问。保留参数 {"数量":3}。\n\x60\x60\x60\n原样代码\n\x60\x60\x60\n周五紫色对表。'
        base = analyze_and_translate(original, direction="to_dragon", custom_rules=[{"pattern": "紫色对表", "replacement": "确认"}])
        result = parse_ai_translation_response(raw, original, engine_name="local_model", fallback_result=base, direction="to_dragon")
        self.assertEqual(result["translatedText"], raw)
        self.assertEqual(result["highlights"][-1]["ruleId"], "custom-1")
        self.check_report(result)
