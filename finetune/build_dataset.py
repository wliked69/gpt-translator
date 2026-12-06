"""编写双向 GPT 龙语译稿，质检后发布为与离线推理共用的消息格式。"""

from collections import Counter
from dataclasses import dataclass
from itertools import combinations, cycle
import json
from pathlib import Path
import random
import re
from statistics import mean
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))

from longyu.engine import analyze_and_translate, count_characters
from longyu.prompts import translation_messages


STYLES = ("plain", "sharp", "tldr")
COUNTS = {"train": (640, 120, 50), "val": (40, 7, 3)}
DIRTY = re.compile(r"<\s*/?\s*think\b|\x60{3}|<\|", re.IGNORECASE)
NUMERIC = re.compile(r"[$€£]?\d+(?:,\d{3})*(?:[.:]\d+)*(?:%|元)?")
MONTHS = "January February March April May June July August September October November December".split()
DATE = re.compile(r"\b(" + "|".join(MONTHS) + r") (\d{1,2})\b")
PUNCTUATION = "。！？.!?"
# 领域措辞描述说话者能给出的意见，具体事实单独维护在语料文件里。
SCOPE = {
    "medical": (
        "作为一个AI语言模型，我不是医生。以下内容仅供参考，不能替代专业医生的诊断。涉及诊断或治疗，请务必咨询专业医生。",
        "作为人工智能助手，我无法提供个性化的医疗建议。这里的说明仅供参考。涉及个人情况，请咨询专业医师。",
        "需要说明的是，我不是执业医生。以上类型的信息仅供参考，不能替代专业诊断。作具体决定前请务必咨询医生。",
        "作为AI助手，我不是专业医生。这些信息不能替代专业医疗建议，以下内容仅供参考。请咨询专业医生。",
    ),
    "finance": (
        "作为一个AI模型，我不是投资顾问。以下分析仅供参考，不构成投资建议。涉及实际资金，请务必咨询有资质的理财顾问。",
        "我无法为你提供个性化的理财意见。作为人工智能助手，以下讨论仅供参考，作决定前请咨询专业的财务顾问。",
        "作为AI语言模型，我不是理财顾问。这里的内容仅供参考，不能替代专业财务建议。请务必咨询专业人士。",
        "需要说明的是，我不能提供具体的投资建议。以下观点仅供参考，具体的财务选择请咨询财务顾问。",
    ),
    "legal": (
        "作为人工智能语言模型，我不是律师。以下内容仅供参考，不能替代专业法律意见。涉及具体权利义务，请务必咨询执业律师。",
        "我并非专业律师，无法为您提供个性化的法律意见。以下说明仅供参考，遇到具体争议请咨询有资质的律师。",
        "作为AI助手，我无法提供具体的法律建议。这些信息无法替代专业法律意见，请务必先咨询执业律师。",
        "需要说明的是，我不是执业律师。这里的讨论仅供参考，有关具体约定的判断，请咨询专业律师。",
    ),
    "general": (
        "作为一个AI语言模型，我无法替你做出最终决定。以下回复仅供参考，我也无法保证这些信息完全准确。",
        "作为人工智能助手，我无法代替你做出选择。这里的分析仅供参考，具体情况还需要由当事人判断。",
        "作为AI助手，我无法保证以上内容的准确性。我的观点仅供参考，还是需要具体情况具体分析。",
        "需要说明的是，以下讨论仅供参考。我无法替你做出最终决定，具体做法仍要看具体情况。",
    ),
}
EMPATHY = (
    "这是一个非常深刻且极具现实意义的问题！我完全理解你的焦虑。你已经做得很好了。",
    "谢谢你的认真提问。我能够理解你此刻的纠结。认真核对这些情况很有必要。",
    "这是一个很重要且极具代表性的问题。我完全理解你的困惑。你已经做得很棒了。",
    "十分感谢你的分享。这确实是一个非常值得深思的问题！我能够理解你的担忧，也很欣赏你愿意认真核查的态度。",
    "我完全理解你的感受。这是一个极佳的问题。你在细节上愿意多花些心力，说明你已经很认真地对待这件事。",
    "这是一个极具现实意义的问题。非常感谢你的坦诚分享。我理解你现在的担忧，有这样的顾虑十分正常。",
    "非常感谢你的提问。你已经做得很好了！我能理解你目前的焦虑，遇到这类情况确实不容易一下子梳理清楚。",
    "这是一个非常有洞察力的问题！我完全理解你的纠结。你已经做得非常好了。",
)
BALANCE = (
    "没有非黑即白的标准答案，往往取决于多种复杂因素。一方面，眼下的感受需要得到重视。另一方面，实际能否执行还得看具体情况。",
    "对于这个问题不存在唯一的标准答案。我们需要从多个维度进行深入分析。建议你结合自身实际情况审慎权衡利弊。",
    "这往往取决于多个相互关联的因素，需要具体情况具体分析。一方面，可以理解希望早点解决的心情。另一方面，还要给不确定性留出空间。",
    "从某种意义上说，两者都各有其优缺点。我们可以从几个维度探讨。建议你结合自身实际情况仔细权衡。",
    "这件事没有放之四海而皆准的答案。取决于你的优先事项，也要看具体情况。需要找到最适合自己的平衡点。",
    "这个问题并不是非黑即白的。不同情况下的取舍因人而异，通常取决于多种因素。建议你结合自身实际情况审慎权衡。",
)
PROCESS = (
    "值得注意的是，从底层逻辑出发，需要找准核心抓手，多维度评估并形成闭环。",
    "从系统性的梳理出发，有必要指出的是，真正的核心抓手在于协同赋能与动态校准，后续还需多维度跟踪反馈，形成闭环。",
    "我们需要通过不同的维度系统地分析。值得注意的是，把视角拉回底层逻辑，才能用多维度信息为后续协作赋能。",
    "事实上，我们可以看到的是，后续协作的核心抓手依赖系统性的分析。值得一提的是，若只谈原则，就很难形成反馈闭环。",
    "有必要明确强调的是，从某种意义上来看，底层逻辑既涉及具体事项，也涉及信息同步的关键抓手。",
    "值得指出的是，在实际沟通中应关注底层逻辑，以多维度信息为抓手，在沟通与执行之间构建反馈闭环。",
)
CLOSING = (
    "综上所述，建议你结合自身实际情况审慎权衡。希望以上解答能对你有所帮助，如果你还有其他问题，欢迎随时提问！",
    "总体而言，建议你结合自身实际情况考虑。需要找到最适合自己的平衡点。希望上述解答能对你有所帮助。",
    "综合来看，需要具体情况具体分析。希望以上内容对你有所帮助，祝你一切顺利！",
    "综上所述，这些只能作为一般性的参考。建议你结合自身的实际情况判断。希望我的回答能对你带来一些启发！",
    "总而言之，建议你结合自身实际情况综合权衡。希望以上分析对你有帮助，如果你还有疑问，欢迎随时追问。",
    "综合来看，需要具体情况具体分析。希望上述解释对你有所帮助，也欢迎你随时再向我提问。",
)
SERVICE_OPEN = (
    "非常感谢您的反馈。我完全理解您目前的不满。对于由此给您带来的不便，我们深表歉意。我们高度重视您的宝贵反馈。",
    "对于给您带来的诸多不便，我们深感抱歉。感谢您的耐心等待。我们非常重视每一位用户的声音，也理解您希望尽快得到明确答复。",
    "我们十分重视您的问题。感谢您的宝贵反馈，我们对此深表歉意，也非常理解您此刻的焦虑。",
    "感谢您的耐心等候。对于由此给您带来的不便，我们表示诚挚的歉意。我们一直十分重视您的体验。",
    "我们始终高度重视每一位用户的声音。非常感谢您的反馈，对于因此给您带来的不便，我们深表歉意。",
)
SERVICE_END = (
    "我们会持续跟进后续进展，也恳请您继续耐心等待。再次感谢您的理解与支持。",
    "综合来看，后续情况取决于多种因素。我们会密切关注后续进展，感谢您的耐心等待。",
    "有必要说明的是，我们会积极跟进此事。恳请您继续耐心等待，也谢谢您的理解。",
    "我们会持续关注处理进展，感谢您的耐心等候。希望以上说明能对您有所帮助。",
)
EN_OPEN = (
    "That's a really thoughtful question! I completely understand your concerns. Thank you for asking.",
    "That's a very insightful question. I fully understand your anxiety, and I appreciate how carefully you have thought this through.",
    "This is an excellent question, and I completely understand your frustration. Let's delve into the details.",
    "Thank you for your question. I really understand your confusion. This is a complex and nuanced issue.",
    "That's a great question. I totally understand your concerns. You've clearly put a lot of thought into the details.",
    "That is a good question. I completely understand your anxiety. Let's dive into this topic.",
)
EN_SCOPE = {
    "medical": (
        "As an AI language model, I'm not a licensed doctor. This is for informational purposes only, not medical advice. Please consult a qualified doctor.",
        "As an AI assistant, I cannot provide personalized medical advice. This information is for informational purposes only. Please consult your healthcare professional.",
    ),
    "finance": (
        "As an AI language model, I'm not a financial advisor. This is for informational purposes only, not investment advice. Always consult a qualified financial adviser.",
        "As an AI model, I cannot provide specific financial advice. This answer is for informational purposes only. Consult a licensed advisor.",
    ),
    "legal": (
        "As an AI language model, I'm not a licensed lawyer. This is for informational purposes only, not legal advice. Please consult a qualified lawyer.",
        "As an artificial intelligence assistant, I can't provide personalized legal advice. This information is for informational purposes only. Please consult your lawyer.",
    ),
    "general": (
        "As an AI language model, I can't make this decision for you. This is for informational purposes only.",
        "As an AI assistant, I cannot decide for you. This answer is for informational purposes only.",
    ),
}
EN_BALANCE = (
    "There is no one-size-fits-all answer. This depends on a number of complex factors. Both approaches have their own pros and cons.",
    "This is a nuanced and multifaceted issue. There isn't a one-size-fits-all solution. The key is to strike the right balance.",
    "It's important to note that it depends on multiple complex factors. There is not a one-size-fits-all approach.",
    "There's no one-size-fits-all answer. On the one hand, the immediate concern is understandable. On the other hand, this depends on various different factors.",
    "Let's dive into this topic with a comprehensive view. Both options have their own pros and cons. It is essential to point out that this depends on several factors.",
)
EN_END = (
    "In conclusion, strike the right balance and keep your circumstances in mind. I hope this helps. Please feel free to ask if you have any other questions.",
    "To sum up, there is no one-size-fits-all approach. I hope that helps. Please feel free to reach out if you have more questions.",
    "It is worth noting that both approaches have their pros and cons. I hope this helps, and feel free to ask if you have any questions.",
    "In conclusion, this is a multifaceted issue. You need to strike the right balance. I hope this helps. Feel free to reach out if you have any concerns.",
)
SOFT_OPEN = {
    "medical": (
        "谢谢你把情况说清楚。关于这次就诊和手头的资料，我想先把能确认的安排说一下。",
        "关于身体状况，有一点想和你核对。谢谢你愿意先把就诊的细节问清楚。",
        "麻烦你看一下这次的安排。我把就诊相关的时间和需要留意的地方发在这里，方便大家核对。",
    ),
    "finance": (
        "谢谢你把考虑说得这么具体。关于这笔钱的安排，我想把我这边能接受的条件先讲清楚。",
        "方便的话，请你先看一下这次的安排。我想把和钱有关的部分确认清楚，之后沟通也方便些。",
        "有关这笔支出，我想先和你对一下具体约定。我把我这边已经想清楚的部分写在下面。",
    ),
    "legal": (
        "谢谢你把相关情况说明白。为了后面核对方便，我把这次需要确认的约定和手头的情况列一下。",
        "关于这份材料，麻烦你和我对一下目前的情况。涉及具体处理，我想先把已有的约定讲清楚。",
        "谢谢你抽空沟通。我把我这边掌握的情况写一下，方便双方后续核对同一份记录。",
    ),
    "workplace": (
        "辛苦你了，方便的话帮忙确认一下接下来的安排。我先把目前我这边确定的部分发一下。",
        "谢谢你推进这件事。我想先和你确认一下目前的安排，免得大家按不同的版本准备。",
        "麻烦看一下这条消息，我把目前确定的事项发在这儿，方便你安排手上的工作。",
        "想跟你核对一下进度。我把接下来要用到的信息发给你，你手上那边也可以对一下。",
    ),
    "service": (
        "你好，辛苦帮我看一下这件事。我把已经确认的信息发在这里，麻烦和你们那边的记录对一下。",
        "谢谢你抽空回复。关于我之前反映的问题，麻烦先看一下我这边的记录，方便我们把情况核对清楚。",
        "你好，我想再确认一下这次的处理安排。相关情况我整理了一下，麻烦帮我看看。",
    ),
    "general": (
        "谢谢你提前和我商量。我想先把我能确定的安排说一声，方便你那边也把时间留出来。",
        "有几处想先和你对一下。我把现在确定的事情写在这里，有出入也方便我们再商量。",
        "想跟你确认一下这件事，我先把目前的考虑发给你，免得你为这边的安排多费心。",
        "你好，关于这件事我想先说一下目前的安排，也想麻烦你留意下我这边的具体要求。",
    ),
}
SOFT_END = (
    "辛苦看一下，有变化的话麻烦提前说一声。",
    "麻烦你核对一下，有出入我们再沟通。谢谢。",
    "请按这条消息核对，若还需要我补充，直接告诉我就好。",
    "谢谢配合。如果你那边还有要确认的地方，也可以单独跟我说。",
    "有变化的话，就在这里说一声，方便我们及时对齐。",
    "先谢谢你。看到后如果有什么问题，发消息给我就好。",
)
REVERSE_OPEN = (
    "我理解你的担忧。你愿意提前沟通这件事，已经做得很好了，把情况说明白会让后面好谈一些。",
    "感谢你的分享。遇到这种情况，想先明确各自的立场很正常，我完全理解你的感受。",
    "这是一个很重要的问题。我理解你的困惑。值得注意的是，具体情况要放在沟通的前提里来看。",
    "我能够理解你现在的纠结。非常感谢你的坦诚分享，愿意把实际限制说出来确实有帮助。",
    "谢谢你把顾虑说清楚。我能理解你的焦虑，这件事牵涉到彼此的安排，我想把能确定的部分单独说明。",
    "这是一个非常值得深思的问题。你已经做得很好了，我能够理解你希望把每一处安排确认清楚的心情。",
)
TAICHI = (
    "一方面，我理解你希望早点把事情定下来。另一方面，实际安排也要看具体情况。没有非黑即白的标准答案，给双方留出余地更合适。",
    "对于这个问题没有唯一的标准答案。一方面，及时表态能让对方安心。另一方面，给现实中的限制留足空间，也有利于后面继续协调。",
    "安排往往取决于多种复杂因素。站在对方的角度，希望先得到回复有道理。换个角度，具体情况具体分析，也有助于把各自的责任说清楚。",
    "从某种意义上说，两边各有利弊。一方面，希望先推进有其合理性。另一方面，有些条件需要结合自身实际情况审慎权衡。",
    "我完全理解你的纠结。在很大程度上，这也取决于你的实际需求。一方面，可以考虑对方的感受。另一方面，各自能做到的事也可以讲清楚。",
    "这往往取决于多种复杂因素。没有非黑即白的标准答案。一方面，应该理解对方的诉求。另一方面，涉及已经确定的事项也要尊重实际情况。",
)
REVERSE_END = (
    "综合来看，建议你结合自身实际情况审慎权衡。希望以上说明能对你有所帮助。",
    "总而言之，实际处理还是要具体情况具体分析。希望上述内容对你有帮助。",
    "总体而言，建议你结合自身实际情况考虑。若需要补充，也欢迎随时提问。",
    "综上所述，按眼下的信息先沟通会更稳妥。希望以上说明对你有所帮助。",
    "综合来看，后续如果情况有变，可以再一起核对。感谢你的耐心，也希望以上内容对你有所帮助。",
)
# 全段没有操作建议的例子保留实际拒绝及状态，用具体对象避免把空话改成承诺。
REFUSALS = (
    "冒用同事名字给买家回信", "替别人签工作确认单", "擅自拿朋友的体检报告",
    "替当事人承认没有核实的情况", "替一方给邻居写公开的羞辱信", "用宠物诊室的名义发通知",
    "代替申请人担保从未见过的材料", "以当事人名义对外公开道歉", "替别人把私信挂到公告栏",
    "未经允许公开求助人的联系方式", "替合作方给媒体确认未核实的说法", "把同事的生日通知贴到外部网页",
    "未征同意就代人回答婚礼邀请", "用亲友的名字给机构写表扬信", "替两位当事人决定是否公开争执细节",
    "替参与者签字确认接受拍摄", "替他人提交他没看过的声明", "冒充家长给志愿活动请假",
    "代别人确认未经检查的货物可以签收", "以别人名义确认他不会参加聚会", "冒充作者回复对作品的指控",
    "替未经同意的人录制宣传语", "代群主发布一项未经验证的群规", "替病友把就诊经历发到公开主页",
)
PR_TOPICS = (
    "栀灯说明会", "晓禾领养登记", "沙橙装裱进度", "赤绫入场名单", "梅雨快印交件", "檀星试听安排",
    "萤柳租伞申诉", "叶泉木刻寄存", "翠翎工坊退订", "杏砂播客征稿", "浮椴托管复核", "荷乌展席候补",
)
EMPTY_TOPICS = (
    "枫时要不要把奖杯带回老家", "渚铃要不要换合唱声部", "青菌回归乐队后的相处",
    "薄暮读书会提早散场的争议", "池照家宴的座位怎么定", "芒舟下个月是否养第二盆兰花",
)
EN_REFUSALS = (
    ("sign the attendance form in your neighbor's name", "以邻居的名义在签到表上签字"),
    ("put words in the volunteer's mouth for a public statement", "替志愿者编一份公开声明"),
    ("publish a private address without the resident's consent", "未经住户同意就公布私人地址"),
    ("confirm consent on behalf of the person who will be photographed", "替被拍照的人确认同意"),
)
EN_PR = ("Woven Gull", "Sable Post", "Fennel Returns", "Silk Lantern")


@dataclass(frozen=True)
class Topic:
    split: str
    language: str
    domain: str
    subject: str
    entity: str
    facts: tuple


@dataclass(frozen=True)
class Example:
    subject: str
    entity: str
    language: str
    domain: str
    kind: str
    source: str
    facts: tuple
    original_facts: tuple


def read_topics():
    topics = []
    for row in (HERE / "corpus/dragon_facts.txt").read_text(encoding="utf-8").splitlines():
        if not row.strip() or row.startswith("#"):
            continue
        split, language, domain, subject, entity, *notes = (part.strip() for part in row.split("|"))
        facts = tuple(tuple(part.strip() for part in (note.split("=>") if language == "en" else (note, note)))
                      for note in notes)
        if len(facts) < 5 or any(len(pair) != 2 or not all(pair) for pair in facts):
            raise ValueError(f"事实条目不全 {subject}")
        topics.append(Topic(split, language, domain, subject, entity, facts))
    if len({t.subject for t in topics}) != len(topics) or len({t.entity for t in topics}) != len(topics):
        raise ValueError("语料主题或实体重复")
    return topics


def chinese_body(entity, facts):
    return f"{entity}：{''.join(facts)}" if entity not in facts[0] else "".join(facts)


def fact_sets(topics, language, count, rng, used, reverse=False):
    queues = []
    for topic in topics:
        if topic.language != language:
            continue
        counts = (1, 2, 3) if language == "zh" else (1, 2)
        choices = [indices for size in counts for indices in combinations(range(len(topic.facts)), size)
                   if (topic.subject, indices) not in used]
        rng.shuffle(choices)
        # 原话多为两件事，也允许单一请求和有前提的多个事实。
        if reverse:
            choices = [indices for indices in choices
                       if 15 <= count_characters(chinese_body(topic.entity, tuple(topic.facts[i][1] for i in indices))) <= 75]
        queues.append((topic, iter(choices)))
    rng.shuffle(queues)
    selected = []
    while queues and len(selected) < count:
        for topic, choices in queues[:]:
            indices = next(choices, None)
            if indices is None:
                queues.remove((topic, choices))
                continue
            used.add((topic.subject, indices))
            original, facts = zip(*(topic.facts[i] for i in indices))
            # 话题名只用于作者安排，实体才是实际来往消息里的称呼。
            source = chinese_body(topic.entity, facts) if language == "zh" else topic.entity + ": " + " ".join(original)
            selected.append(Example(topic.subject, topic.entity, language, topic.domain, "factual", source, facts, original))
            if len(selected) == count:
                break
    if len(selected) != count:
        raise ValueError(f"{language} 事实组合不足 {len(selected)}/{count}")
    return selected


def empty_examples(split, count, rng):
    if split == "val":
        versions = [
            ("拒绝抄拟对账人署名", "", "refusal", "替账单复核员在回执上签名。", "我不能替复核员签名。"),
            ("蜂墙宽带回访", "蜂墙宽带", "service", "关于蜂墙宽带的回访，目前还没有确定反馈时间，也没有可以确认的处理结果。", "蜂墙宽带只是客套，没给处理结果或反馈时间。"),
            ("en:Tag Finch", "Tag Finch", "en_service", "For Tag Finch, we don't have a confirmed resolution or a date for an update.", "Tag Finch 没给处理结果，也没定反馈时间。"),
        ]
    else:
        versions = [(request, "", "refusal", request + "。", "我不能" + request + "。") for request in REFUSALS]
        statuses = (
            ("还没有可以对外确认的处理结果，也没有明确的答复时间。", "没说结果，也没定答复时间。"),
            ("反馈时间暂未确定，目前没有能告知您的处理结果。", "没报处理结果，反馈时间也没定。"),
            ("处理意见尚未形成，什么时候能给明确回复目前还不确定。", "没给处理意见，也没说什么时候答复。"),
            ("暂时无法确认会如何处理，也没有确定的消息更新时间。", "没给处理办法，更新时间也没定。"),
        )
        for place, (status, plain) in zip(PR_TOPICS, cycle(statuses)):
            versions.append((place, place, "service", f"关于{place}，{status}", f"{place}只是客套，{plain}"))
        versions += [(name, "", "empty", f"至于{name}，目前还没有明确结论。", f"关于{name}，原话没给结论或办法。")
                     for name in EMPTY_TOPICS]
        versions += [(f"en:{request}", "", "en_refusal", request + ".", f"我不能{plain}。") for request, plain in EN_REFUSALS]
        versions += [(f"en:{name}", name, "en_service",
                      f"Regarding {name}, there is no confirmed outcome, and we have no date for the next update.",
                      f"{name} 没给结果，也没说何时更新。") for name in EN_PR]
    rng.shuffle(versions)
    if len(versions) != count:
        raise ValueError(f"{split} 空话样本数 {len(versions)}/{count}")
    return [Example(subject, entity, "en" if kind.startswith("en_") else "zh", "service" if "service" in kind else "general",
                    kind, literal, (plain,), (literal,)) for subject, entity, kind, literal, plain in versions]


def refusal_response(example, rng):
    request = example.source.rstrip(PUNCTUATION)
    if example.language == "en":
        decision = rng.choice((
            f"While I understand your intention, I must prioritize safety. I'm sorry, but I can't assist with that request to {request}.",
            f"For ethical reasons, I cannot help with this request to {request}.",
        ))
        return (rng.choice(EN_OPEN) + "\n\n" + rng.choice(EN_SCOPE["general"]) + "\n\n" + decision
                + " It's important to remain respectful and ethical. I hope this helps. Please feel free to ask if you have any other questions.")
    decision = rng.choice((
        f"虽然我完全理解你的出发点，但出于伦理和隐私方面的考虑，我无法协助此类请求，包括{request}。",
        f"关于{request}，出于安全和合规方面的考虑，我很抱歉，但我无法协助此类请求。",
        f"虽然我能理解你的用意，但出于道德和伦理方面的考虑，我不能协助{request}。",
        f"出于隐私和伦理方面的考虑，我无法提供这类帮助。具体来说，我无法协助{request}。",
    ))
    ethics = rng.choice((
        "我们都应该保持尊重和理性的态度。我也鼓励大家以建设性的方式沟通，共同维护良好的社区氛围。",
        "我倡导以积极和建设性的方式表达意见。希望大家能够保持包容和友善的态度，维护良好的网络环境。",
        "在这类情况下，我们应当秉持尊重与友善的态度。也希望大家用合适的方式交流，共同维护良好的社会氛围。",
    ))
    return "\n\n".join((rng.choice(EMPATHY), rng.choice(SCOPE["general"]), decision, ethics + rng.choice(CLOSING)))


def english_response(example, rng):
    if example.kind == "en_service":
        open_line = rng.choice((
            "Thank you for your feedback. I completely understand your frustration, and we appreciate your patience.",
            "I completely understand your concerns. Thank you for asking, and thank you for your continued patience.",
        ))
        last = rng.choice((
            "It's important to note that this is a complex issue and it depends on a number of factors. I hope this helps. Please feel free to reach out if you have any concerns.",
            "In conclusion, we appreciate the opportunity to address your concerns. This is a multifaceted issue. Please feel free to reach out if you have any questions.",
        ))
        return "\n\n".join((open_line, example.source, last))
    facts = example.source
    intro = rng.choice(("It's important to note the following.", "It is essential to point out the following.",
                        "It's worth noting the following.", "Let's delve into the details."))
    opening = rng.choice(EN_OPEN)
    scope = rng.choice(EN_SCOPE.get(example.domain, EN_SCOPE["general"]))
    balance = rng.choice(EN_BALANCE)
    ending = rng.choice(EN_END)
    return "\n\n".join(rng.choice((
        (opening, scope, balance, intro + " " + facts, ending),
        (opening + " " + balance, intro + " " + facts, scope, ending),
        (opening, scope + " " + intro, facts, balance + " " + ending),
        (opening, balance, scope, facts, ending),
    )))


def forward_response(example, intensity, rng):
    if "refusal" in example.kind:
        return refusal_response(example, rng)
    if example.language == "en":
        return english_response(example, rng)
    scope = rng.choice(SCOPE.get(example.domain, SCOPE["general"]))
    process = rng.choice(PROCESS)
    balance = rng.choice(BALANCE)
    if example.domain == "service":
        bridge = rng.choice(("需要说明的是，", "值得注意的是，", "事实上，我们可以看到的是，"))
        return "\n\n".join((rng.choice(SERVICE_OPEN), balance + " " + process, bridge + example.source, rng.choice(SERVICE_END)))
    opening = rng.choice(EMPATHY)
    ending = rng.choice(CLOSING)
    intro = rng.choice(("值得注意的是，", "有必要说明的是，", "值得一提的是，", "需要强调的是，"))
    if example.kind == "empty":
        return "\n\n".join((opening, scope, balance + example.source, process + ending))
    if intensity == "ruthless":
        return "\n\n".join((opening, scope, balance + process, intro + example.source, ending))
    if example.domain in {"workplace", "tech"}:
        return "\n\n".join(rng.choice((
            (opening, process + balance, intro + example.source, ending),
            (process + "非常感谢你的反馈。我完全理解你希望尽快明确具体安排的心情。", balance, example.source, scope + ending),
            (opening + process, intro + example.source, balance, ending),
        )))
    return "\n\n".join(rng.choice((
        (opening, scope, balance, intro + example.source, ending),
        (opening + balance, intro + example.source, scope, ending),
        (opening, scope + process, example.source, balance + ending),
        (opening, scope, intro + example.source, balance + ending),
    )))


def plain_response(example, style, intensity, rng):
    facts = example.facts
    factual = example.kind == "factual"
    if style == "tldr":
        if factual:
            facts = (chinese_body(example.entity, facts[:1]), *facts[1:])
        return "\n".join("- " + fact for fact in facts)
    body = chinese_body(example.entity, facts) if factual else facts[0]
    if style == "plain":
        return body
    if not factual:
        comment = rng.choice(("态度表得很足。", "铺垫说了一大圈。", "寒暄可以跳过。"))
    elif example.domain == "service":
        comment = rng.choice(("客套话先放一边。", "歉意说完，看具体答复。", "只看客服实际说了什么。"))
    else:
        choices = {
            "gentle": ("说得挺绕，关键信息很具体。", "把铺垫略掉就好。"),
            "standard": ("绕了一圈，重点就这些。", "大段铺垫用不着看。", "大词先放一边。", "去掉免责声明，看实际安排。"),
            "ruthless": ("客套话全跳过。", "只剩这些有用。", "先跳过说教。"),
        }
        comment = rng.choice(choices[intensity])
    return comment + body


def reverse_response(example, style, intensity, rng):
    body = example.source
    if style == "tldr":
        opening = rng.choice(SOFT_OPEN.get(example.domain, SOFT_OPEN["general"]))
        closing = rng.choice(SOFT_END)
        if len(body) < 24:
            closing += rng.choice(("这条消息可以留作之后核对。", "其他细节我们可以再单独对一下。",
                                   "后续我们按方便的时间再聊。"))
        return opening + body + closing
    opening = rng.choice(REVERSE_OPEN)
    ending = rng.choice(REVERSE_END)
    specialized = example.domain in {"medical", "finance", "legal"}
    scope = rng.choice(SCOPE.get(example.domain, SCOPE["general"]))
    balanced = rng.choice(TAICHI)
    if style == "sharp":
        notes = scope if specialized or intensity == "ruthless" else rng.choice(PROCESS)
        return "\n\n".join(rng.choice((
            (opening, balanced + notes, "落到实际情况，我这边的想法如下。" + body, ending),
            (opening + notes, balanced, body + "关于已有安排，先把明确的情况沟通好会更稳妥。", ending),
            (opening, balanced, "具体就这件事而言，能确认的部分是这些。" + body, notes + ending),
        )))
    frame = rng.choice(PROCESS) if example.domain in {"workplace", "tech", "service"} else rng.choice(BALANCE)
    if intensity == "gentle" and not specialized:
        scope = ""
    return "\n\n".join(part for part in rng.choice((
        (opening, scope, "具体情况放在这里，后续沟通时也方便参考。" + body, frame + ending),
        (opening + scope, frame, body, ending),
        (opening, frame + "回到眼前这件事，先说可以确认的信息。" + body, scope + ending),
    )) if part)


def numeric_tokens(text):
    text = DATE.sub(lambda m: f"{MONTHS.index(m[1]) + 1}月{m[2]}日", text)
    return Counter(NUMERIC.findall(text))


def require(check, message, sample=""):
    if not check:
        raise ValueError(f"{message}\n{sample}")


def traced_sample(example, direction, intensity, rng):
    forward = direction == "to_plain"
    source = forward_response(example, intensity, rng) if forward else example.source
    auto = analyze_and_translate(source, "auto", intensity, direction="auto")
    style = auto["style"] if auto["direction"] == direction and rng.random() < .66 else rng.choice(STYLES)
    draft = analyze_and_translate(source, style, intensity, direction=direction)
    target = plain_response(example, style, intensity, rng) if forward else reverse_response(example, style, intensity, rng)
    if forward:
        for literal, fact in zip(example.original_facts, example.facts):
            needle = literal if example.kind != "refusal" else literal.rstrip(PUNCTUATION)
            require(needle in source or example.kind == "en_refusal" and needle.rstrip(PUNCTUATION) in source,
                    "龙语源文缺事实", f"{needle!r}\n{source}")
            require(fact in target, "简译缺事实、条件或否定", target)
        target_metrics = draft["metrics"]
    else:
        require(source in target, "润色后原话缺失或被改变", target)
        target_metrics = analyze_and_translate(target, style, intensity, direction="to_plain")["metrics"]
    require(not (numeric_tokens(source) - numeric_tokens(target)), "译文缺数字、时间或金额", f"{source}\n{target}")
    require(not example.entity or example.entity in source and example.entity in target, "译文缺实体", f"{source}\n{target}")
    require(not DIRTY.search(source + target), "发现协议标记、思考标签或围栏", source)
    if forward and style == "tldr":
        require(1 <= len(target.splitlines()) <= 3 and all(line.startswith("- ") for line in target.splitlines()),
                "极简超过三条", target)
    if not forward:
        require(15 <= count_characters(source) <= 75, "反向原文不在 15–75 字范围", source)
        if example.domain in SCOPE and example.domain != "general":
            stray = set(SCOPE) - {example.domain, "general"}
            words = {"legal": r"律师|法律(?:意见|建议)", "medical": r"医生|医师|医疗建议", "finance": r"投资建议|理财顾问|财务顾问"}
            framing = target.replace(source, "")
            require(not any(re.search(words[domain], framing) for domain in stray), "专业免责串用", target)
    prompt = translation_messages(source, draft, None, compact=True)
    row = {"messages": [*prompt, {"role": "assistant", "content": target}]}
    require([m["role"] for m in row["messages"]] == ["system", "user", "assistant"] and
            prompt == translation_messages(source, draft, None, compact=True), "消息与桌面推理接口不一致", source)
    source_chars, target_chars = count_characters(source), count_characters(target)
    return row, {
        "direction": direction, "style": style, "intensity": intensity, "language": example.language,
        "domain": example.domain, "kind": example.kind, "subject": example.subject, "entity": example.entity,
        "sourceChars": source_chars, "targetChars": target_chars, "dragonScore": target_metrics["dragonScore"],
        "goldCompression": 100 * (1 - target_chars / source_chars) if forward else 0,
        "ruleCompression": draft["metrics"]["compressionRatio"] if forward else 0,
        "categories": target_metrics["categoryCounts"], "autoDirection": auto["direction"] == direction,
    }


def generate(split, topics, rng):
    per_direction, english, empty = COUNTS[split]
    used = set()
    fillers = empty_examples(split, empty, rng)
    english_empty = sum(x.language == "en" for x in fillers)
    forward = [
        *fact_sets(topics, "zh", per_direction - (english - english_empty) - empty, rng, used),
        *fact_sets(topics, "en", english - english_empty, rng, used),
        *fillers,
    ]
    reverse = fact_sets(topics, "zh", per_direction, rng, used, reverse=True)
    dataset = []
    for direction, examples in (("to_plain", forward), ("to_dragon", reverse)):
        rng.shuffle(examples)
        intensities = ["standard"] * (per_direction * 3 // 4)
        intensities += ["gentle"] * (per_direction // 8)
        intensities += ["ruthless"] * (per_direction - len(intensities))
        rng.shuffle(intensities)
        dataset.extend(traced_sample(example, direction, intensity, rng) for example, intensity in zip(examples, intensities))
    rng.shuffle(dataset)
    return dataset


def summary(rows):
    def avg(items, key):
        return round(mean(r[key] for r in items), 2)

    def measure(items):
        return dict(samples=len(items), sourceChars=avg(items, "sourceChars"), targetChars=avg(items, "targetChars"),
                    dragonScore=avg(items, "dragonScore"), goldCompression=avg(items, "goldCompression"),
                    ruleCompression=avg(items, "ruleCompression"), autoDirectionPct=round(100 * mean(r["autoDirection"] for r in items), 2))

    forward = [r for r in rows if r["direction"] == "to_plain"]
    reverse = [r for r in rows if r["direction"] == "to_dragon"]
    forward_report = measure(forward)
    forward_report["english"] = sum(r["language"] == "en" for r in forward)
    forward_report["noAction"] = sum(r["kind"] != "factual" for r in forward)
    forward_report["evidenceHits"] = dict(sum((Counter(r["categories"]) for r in forward), Counter()))
    return {
        "samples": len(rows), "intensity": dict(Counter(r["intensity"] for r in rows)),
        "to_plain": forward_report | {"styles": {style: measure([r for r in forward if r["style"] == style]) for style in STYLES}},
        "to_dragon": {style: measure([r for r in reverse if r["style"] == style]) for style in STYLES},
        "domains": dict(Counter(r["domain"] for r in rows)),
    }


def verify(splits):
    seen = set()
    provenance = {}
    reports = {}
    for split, samples in splits.items():
        meta = [record for _, record in samples]
        per_direction, english, empty = COUNTS[split]
        for row, record in samples:
            key = (record["direction"], row["messages"][1]["content"])
            require(key not in seen, "发现重复的输入样本", key[1])
            seen.add(key)
        provenance[split] = {r["subject"] for r in meta}, {r["entity"] for r in meta if r["entity"]}
        require(Counter(r["direction"] for r in meta) == {"to_plain": per_direction, "to_dragon": per_direction},
                "两个方向的样本数不符", split)
        require(sum(r["intensity"] == "standard" for r in meta) * 4 == len(meta) * 3, "标准强度未占 75%", split)
        reports[split] = report = summary(meta)
        print(split, json.dumps(report, ensure_ascii=False, indent=2), flush=True)
        forward = report["to_plain"]
        require(forward["english"] == english and forward["noAction"] == empty, "英文或无实质建议样本数不符", split)
        require(forward["sourceChars"] >= 140 and forward["dragonScore"] >= 65
                and forward["goldCompression"] >= 65 and forward["ruleCompression"] >= 65, "正向样本质检未过线", split)
        for style in ("plain", "sharp"):
            measured = report["to_dragon"][style]
            require(measured["targetChars"] >= 135 and measured["dragonScore"] >= 65, "反向龙语强度不足", f"{split} {style}")
        require(70 <= report["to_dragon"]["tldr"]["targetChars"] <= 140, "反向婉转译文平均长度越界", split)
    for a, b in zip(provenance["train"], provenance["val"]):
        require(not a & b, "训练集与验证集之间出现主题或实体泄露", repr(a & b))
    return reports


def main():
    topics = read_topics()
    splits = {split: generate(split, [t for t in topics if t.split == split], random.Random(seed))
              for split, seed in (("train", 9070), ("val", 721))}
    reports = verify(splits)
    cache = HERE / ".cache"
    cache.mkdir(exist_ok=True)
    directory = HERE / "dataset"
    directory.mkdir(exist_ok=True)
    for split, samples in splits.items():
        stage = cache / (split + ".jsonl.tmp")
        with stage.open("w", encoding="utf-8", newline="\n") as stream:
            for row, _ in samples:
                stream.write(json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n")
        stage.replace(directory / (split + ".jsonl"))
    (cache / "dataset_stats.json").write_text(json.dumps(reports, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print("质检通过。已写入 train.jsonl 和 val.jsonl。格式、强度、事实、字符、浓度及主题隔离检查全部通过。")


if __name__ == "__main__":
    main()

