"""龙语类别、诊断规则与分档精简词表。"""

import re


# Unicode 15.1 标点范围，用于区分“帮到你！”和“帮到你的同事”。
_PUNCTUATION = (
    r"\u0021-\u0023\u0025-\u002a\u002c-\u002f\u003a-\u003b\u003f-\u0040\u005b-\u005d\u005f\u007b"
    r"\u007d\u00a1\u00a7\u00ab\u00b6-\u00b7\u00bb\u00bf\u037e\u0387\u055a-\u055f\u0589-\u058a"
    r"\u05be\u05c0\u05c3\u05c6\u05f3-\u05f4\u0609-\u060a\u060c-\u060d\u061b\u061d-\u061f"
    r"\u066a-\u066d\u06d4\u0700-\u070d\u07f7-\u07f9\u0830-\u083e\u085e\u0964-\u0965\u0970\u09fd"
    r"\u0a76\u0af0\u0c77\u0c84\u0df4\u0e4f\u0e5a-\u0e5b\u0f04-\u0f12\u0f14\u0f3a-\u0f3d\u0f85"
    r"\u0fd0-\u0fd4\u0fd9-\u0fda\u104a-\u104f\u10fb\u1360-\u1368\u1400\u166e\u169b-\u169c"
    r"\u16eb-\u16ed\u1735-\u1736\u17d4-\u17d6\u17d8-\u17da\u1800-\u180a\u1944-\u1945"
    r"\u1a1e-\u1a1f\u1aa0-\u1aa6\u1aa8-\u1aad\u1b5a-\u1b60\u1b7d-\u1b7e\u1bfc-\u1bff"
    r"\u1c3b-\u1c3f\u1c7e-\u1c7f\u1cc0-\u1cc7\u1cd3\u2010-\u2027\u2030-\u2043\u2045-\u2051"
    r"\u2053-\u205e\u207d-\u207e\u208d-\u208e\u2308-\u230b\u2329-\u232a\u2768-\u2775"
    r"\u27c5-\u27c6\u27e6-\u27ef\u2983-\u2998\u29d8-\u29db\u29fc-\u29fd\u2cf9-\u2cfc"
    r"\u2cfe-\u2cff\u2d70\u2e00-\u2e2e\u2e30-\u2e4f\u2e52-\u2e5d\u3001-\u3003\u3008-\u3011"
    r"\u3014-\u301f\u3030\u303d\u30a0\u30fb\ua4fe-\ua4ff\ua60d-\ua60f\ua673\ua67e\ua6f2-\ua6f7"
    r"\ua874-\ua877\ua8ce-\ua8cf\ua8f8-\ua8fa\ua8fc\ua92e-\ua92f\ua95f\ua9c1-\ua9cd\ua9de-\ua9df"
    r"\uaa5c-\uaa5f\uaade-\uaadf\uaaf0-\uaaf1\uabeb\ufd3e-\ufd3f\ufe10-\ufe19\ufe30-\ufe52"
    r"\ufe54-\ufe61\ufe63\ufe68\ufe6a-\ufe6b\uff01-\uff03\uff05-\uff0a\uff0c-\uff0f\uff1a-\uff1b"
    r"\uff1f-\uff20\uff3b-\uff3d\uff3f\uff5b\uff5d\uff5f-\uff65\U00010100-\U00010102\U0001039f"
    r"\U000103d0\U0001056f\U00010857\U0001091f\U0001093f\U00010a50-\U00010a58\U00010a7f"
    r"\U00010af0-\U00010af6\U00010b39-\U00010b3f\U00010b99-\U00010b9c\U00010ead"
    r"\U00010f55-\U00010f59\U00010f86-\U00010f89\U00011047-\U0001104d\U000110bb-\U000110bc"
    r"\U000110be-\U000110c1\U00011140-\U00011143\U00011174-\U00011175\U000111c5-\U000111c8"
    r"\U000111cd\U000111db\U000111dd-\U000111df\U00011238-\U0001123d\U000112a9"
    r"\U0001144b-\U0001144f\U0001145a-\U0001145b\U0001145d\U000114c6\U000115c1-\U000115d7"
    r"\U00011641-\U00011643\U00011660-\U0001166c\U000116b9\U0001173c-\U0001173e\U0001183b"
    r"\U00011944-\U00011946\U000119e2\U00011a3f-\U00011a46\U00011a9a-\U00011a9c"
    r"\U00011a9e-\U00011aa2\U00011b00-\U00011b09\U00011c41-\U00011c45\U00011c70-\U00011c71"
    r"\U00011ef7-\U00011ef8\U00011f43-\U00011f4f\U00011fff\U00012470-\U00012474"
    r"\U00012ff1-\U00012ff2\U00016a6e-\U00016a6f\U00016af5\U00016b37-\U00016b3b\U00016b44"
    r"\U00016e97-\U00016e9a\U00016fe2\U0001bc9f\U0001da87-\U0001da8b\U0001e95e-\U0001e95f"
)


def _compile(source, flags=0):
    return re.compile(source, re.UNICODE | flags)


CATEGORIES = [
    {
        "id": "disclaimer", "label": "免责叠甲", "shortLabel": "叠甲",
        "description": "先划清身份、责任和能力的边界，再回答问题。", "weight": 1.15,
    },
    {
        "id": "bothsides", "label": "端水和稀泥", "shortLabel": "端水",
        "description": "把两边的话都说全，却把取舍留给提问的人。", "weight": 1.05,
    },
    {
        "id": "flattery", "label": "情绪按摩", "shortLabel": "客套",
        "description": "用夸奖、共情或客套的收尾拉长回答。", "weight": 0.9,
    },
    {
        "id": "bureaucracy", "label": "官僚学术水话", "shortLabel": "水话",
        "description": "用公文套话、行业黑话或模糊承诺包装简单的事。", "weight": 1,
    },
    {
        "id": "refusal", "label": "委婉拒答与说教", "shortLabel": "拒答",
        "description": "用立场声明和道德劝告铺垫一句拒绝。", "weight": 1.2,
    },
]

CATEGORY_BY_ID = {item["id"]: item for item in CATEGORIES}


def _rules(category, rows):
    result = []
    for rule_id, regex, subtext, plain, sharp, action, severity, *role in rows:
        result.append({
            "id": rule_id, "category": category, "regex": regex, "subtext": subtext,
            "plainReplacement": plain, "sharpReplacement": sharp, "action": action,
            "severity": severity, "role": role[0] if role else "padding",
        })
    return result


# 夸赞最多两个形容词组，邀请可以带两个限定词。
_PRAISE = (r"(?:(?:非常|相当|十分|特别|极其|很)[ \t]*)?"
          r"(?:深刻|极佳|好|棒|精彩|重要|值得深思|洞察力|(?:极具|颇具|具有|富有|有)(?:现实意义|洞察力|代表性|价值|意思|意义))")
_QUESTION = r"(?:如果|若)[你您]?还?有(?:什么)?(?:任何|其他|别的|更多){0,2}的?(?:问题|疑问)"

PATTERNS = [
    *_rules("disclaimer", [
        ("ai-identity", _compile(
            r"作为(?:一[个名种])?[ \t]*(?:人工智能(?:[ \t]*(?:语言模型|助手|模型))?|AI[ \t]*(?:语言模型|助手|模型)?|大语言模型)", re.IGNORECASE),
         "先报身份，把回答的责任放远一点。", "", "先报个身份，锅放远点", "removed", 3),
        ("professional-advice", _compile(
            r"我(?:并不是|不是|并非)(?:执业|持证|专业)?(?:医生|医师|律师|理财顾问|投资顾问)|(?:我|(?<=[，,；;。]))(?:并)?(?:无法|不能|没法)(?:为你|为您)?提供(?:任何)?(?:个[人性]化的?|具体的?|专业的?)?(?:医疗|医学|诊疗|法律|投资|理财|财务)(?:[、或和/／](?:医疗|医学|诊疗|法律|投资|理财|财务)){0,3}(?:方面的?|上的?)?(?:建议|意见|诊断)"),
         "先声明自己不替专业人士担责。", "", "先把专业责任撇清", "removed", 3),
        ("reference-only", _compile(
            r"(?:以下|以上|上述|下面|这里的|我提供的|我的)的?(?:所有)?(?:分析|观点|总结|介绍|讨论|说明|案例|信息|内容|回答|建议|回复|解答)?都?(?:仅供|仅作|只供)(?:一般性?)?参考|(?:本回答|这些信息)(?:并)?(?:不能|无法|不应)替代(?:专业的?)?(?:医疗|法律|财务)?(?:建议|意见|诊断)|仅供参考"),
         "提前甩锅，采不采纳由你负责。", "", "说错了别找我", "removed", 3),
        ("personal-decision", _compile(
            r"我(?:无法|不能|没法)(?:代替|替)[你您]做出(?:最终的?)?(?:人生的?)?(?:决定(?:或选择)?|选择)(?=$|[\s，,。.!！?？；;])"),
         "把最终决定留给提问的人。", "", "最后还是你拿主意", "removed", 2),
        ("not-a-substitute", _compile(
            r"(?:本回答|这些信息|以上内容)?(?:也|并)?(?:不能|无法|不应)替代(?:专业的?|医生的|律师的|专业医生的)(?:专业)?(?:诊断(?:或治疗)?|建议|意见)"),
         "提醒你这段回答代替不了专业判断。", "", "先把专业责任撇清", "removed", 2),
        ("consult-doctor", _compile(
            r"(?:请(?:务必|一定要)?|建议(?:你|您)?)(?:先|及时)?咨询(?:专业的?|有资质的?|执业的?)?(?:医生|医师)"),
         "把具体判断交给医生。", "问医生", "具体还得问医生", "simplified", 2, "advice"),
        ("consult-lawyer", _compile(
            r"(?:请(?:务必|一定要)?|建议(?:你|您)?)(?:先)?咨询(?:专业的?|有资质的?|执业的?)?律师"),
         "把法律判断交给律师。", "问律师", "具体还得问律师", "simplified", 2, "advice"),
        ("consult-professional", _compile(
            r"(?:请(?:务必|一定要)?|建议(?:你|您)?)(?:先)?咨询(?:专业的?|有资质的?)?(?:理财顾问|财务顾问|顾问|专业人士)"),
         "把最后的判断交给专业人士。", "问专业人士", "最后还是请你另问高明", "simplified", 2, "advice"),
        ("accuracy", _compile(
            r"我(?:也|并)?(?:无法|不能)(?:完全)?保证(?:这些信息|以上内容|回答|信息|内容)?(?:的)?(?:完全|绝对|百分之百)?准确(?:性|无误)?"),
         "提醒你，答案可能有错。", "", "先说好，我也可能说错", "removed", 2),
        ("knowledge-cutoff", _compile(
            r"截[至止](?:到)?我(?:的)?(?:知识库|知识)(?:最后一次|最近一次|最近)?更新(?:的时间|时)?"),
         "交代知识的时间边界。", "据我当时所知", "我只知道当时的情况", "simplified", 2),
        ("en-ai", _compile(
            r"(?a:\b)as an? (?:AI(?: language model| assistant| model)?|artificial intelligence(?: language model| assistant| model)?|large language model)(?a:\b)", re.IGNORECASE),
         "先报身份，把回答的责任放远一点。", "", "先报个身份，锅放远点", "removed", 3),
        ("en-advice", _compile(
            r"(?a:\b)(?:(?:(?:this|it) (?:is |does ))?not (?:constitute )?|i (?:cannot|can['’]t|do not) (?:give|provide) )(?:(?:personalized|professional|specific) )?(?:medical|legal|financial|investment)(?:(?:, (?:or |and )?| or | and |/)(?:medical|legal|financial|investment)){0,3} advice(?a:\b)", re.IGNORECASE),
         "提前划清专业建议的责任。", "", "先把专业责任撇清", "removed", 3),
        ("en-reference", _compile(
            r"(?a:\b)(?:(?:this (?:information|answer)|this|it) is )?for informational purposes only(?a:\b)", re.IGNORECASE),
         "这段内容只让你参考。", "", "说错了别找我", "removed", 3),
        ("en-credentials", _compile(
            r"(?a:\b)i(?: am|['’]m) not (?:a|an) (?:(?:licensed|qualified|medical|financial) )?(?:doctor|lawyer|advis[eo]r|professional)(?a:\b)", re.IGNORECASE),
         "先声明自己不替专业人士担责。", "", "先把专业责任撇清", "removed", 3),
        ("en-consult", _compile(
            r"(?a:\b)(?:please |you should |always )?consult (?:with )?(?:a |your )?(?:(?:qualified|licensed|healthcare|medical|legal|financial) ){0,2}(?:professional|doctor|lawyer|advis[eo]r)(?a:\b)", re.IGNORECASE),
         "把最后的判断交给专业人士。", "咨询专业人士", "具体还得问专业人士", "simplified", 2, "advice"),
    ]),
    *_rules("bothsides", [
        ("no-answer", _compile(
            r"(?:对于)?(?:这个问题|这件事|这道题)?(?:并)?(?:没有|不存在)(?:一[个种])?(?:(?:非黑即白的?|绝对的?|单一的?|唯一的?|明确的?|统一的?|简单的?|放之四海而皆准的?)(?:标准)?|标准)答案|(?:这个问题)?(?:并)?不是(?:简单的)?非黑即白(?:的(?:问题)?)?"),
         "不想站队，先说没有标准答案。", "", "两边都不得罪，主意还是留给你拿", "removed", 3),
        ("many-factors", _compile(
            r"(?:这(?:往往|通常|主要)?|往往|通常)?取决于(?:多种|多个|各种|诸多)(?:不同的?|复杂的?|相互关联的?)?(?:因素|条件)|(?:这(?:也|还)?|往往)?取决于(?:你|您)(?:的)?(?:核心诉求|个人情况|具体情况|实际需求|优先事项)"),
         "说要看情况，没给判断门槛。", "", "翻译一下，得看你自己", "removed", 3),
        ("named-factors", _compile(
            r"(?:这(?:往往|通常|主要)?)?取决于(?:多种|多个|各种|诸多)(?:不同的?|复杂的?)?(?:因素|条件)[，,：: ]*(?:比如|例如|包括)"),
         "铺垫可以略过，后面的条件才有用。", "要看", "条件总算报出来了", "simplified", 2, "term"),
        ("case-by-case", _compile(
            r"(?:需要|要|还得)?具体情况具体分析|因人而异|各有(?:其)?(?:利弊|千秋|优劣)|(?:两者|二者|它们)(?:都)?各有(?:其)?(?:优势和劣势|优缺点)"),
         "两边都留余地。", "", "两头都不得罪", "removed", 2),
        ("depends-on-case", _compile(
            r"(?:这还|这|还)?(?:要|得)看具体情况|视(?:具体)?情况而定"),
         "只说要看情况，还没交代判断依据。", "", "条件说了个寂寞", "removed", 2),
        ("weigh-circumstances", _compile(
            r"建议[你您]结合自身的?实际情况[，,]?[ \t]*(?:审慎|仔细|综合)?(?:权衡(?:利弊)?|考虑|判断)(?=$|[\s，,。.!！?？；;])"),
         "请你自己权衡，却没说衡量什么。", "", "选哪边还是交给你", "removed", 2),
        ("generic-tradeoff", _compile(
            r"既有(?:一定的?|各自的?)?(?:优势|好处)[，, ]*也(?:存在|面临|有)(?:着)?(?:一定的?)?(?:挑战|局限|不足)|(?:需要|要|试着)?找到(?:一个)?最适合(?:你|您)?自己的平衡点"),
         "提醒你做取舍，却没说怎么选。", "", "正反话都说完了，选择题还给你", "removed", 2),
        ("side-first", _compile(
            r"(?<!另)一方面"),
         "先列取舍的一边。", "一方面", "两边的账都摆上了", "decoded", 1, "first"),
        ("side-second", _compile(
            r"另一方面"),
         "再列另一边，把取舍留给你。", "另一方面", "正反话都说全了", "decoded", 2, "second"),
        ("en-depends", _compile(
            r"(?a:\b)(?:it |this |that )?depends on (?:a (?:number|variety|range) of |(?:many|various|several|multiple|different) )(?:complex |different )?factors(?a:\b)", re.IGNORECASE),
         "说要看情况，没给判断门槛。", "", "翻译一下，得看你自己", "removed", 3),
        ("en-no-answer", _compile(
            r"(?a:\b)(?:there (?:is no|is not a|isn['’]t a)|there['’]s no) one[- ]size[- ]fits[- ]all (?:answer|solution|approach)(?a:\b)", re.IGNORECASE),
         "先说没有统一答案。", "", "主意还是留给你拿", "removed", 3),
        ("en-side-first", _compile(
            r"(?a:\b)on (?:the )?one hand(?a:\b)", re.IGNORECASE),
         "先列取舍的一边。", "一方面", "两边的账都摆上了", "decoded", 1, "first"),
        ("en-side-second", _compile(
            r"(?a:\b)on the other hand(?a:\b)", re.IGNORECASE),
         "再列另一边，把取舍留给你。", "另一方面", "正反话都说全了", "decoded", 2, "second"),
        ("en-balance", _compile(
            r"(?a:\b)(?:(?:you (?:need|have) to |the key is to )?strike the right balance|(?:both (?:options|approaches) have |each has )(?:their |its )?(?:own )?pros and cons|i (?:cannot|can['’]t) (?:make (?:this|the|that) decision|decide) for you)(?a:\b)", re.IGNORECASE),
         "提醒你做取舍，却没说怎么选。", "", "选择题还是还给你", "removed", 2),
    ]),
    *_rules("flattery", [
        ("great-question", _compile(
            rf"这(?:确实|真|的确)?是(?:一?[个道])?既?{_PRAISE}(?:[ \t]*(?:而且|并且|且|并|又)[ \t]*{_PRAISE})?的?好?问题"),
         "先夸提问的人，还没开始作答。", "", "问题先夸一遍，答案还没上桌", "removed", 2),
        ("thanks-question", _compile(
            r"(?:非常|十分|衷心)?(?:感谢|谢谢)(?:你|您)(?:的)?(?:精彩|认真|坦诚)?(?:提问|分享|耐心等候|耐心等待|宝贵反馈|反馈)"),
         "用礼貌的开场或致谢缓冲一下。", "", "先送一句客套", "removed", 2),
        ("empathy", _compile(
            r"(?:我|我们)(?:完全|非常|十分|充分|能够|能|深深地)?理解(?:你|您)(?:此刻|现在|目前)?(?:的)?(?:困惑|焦虑|心情|感受|担忧|不满|沮丧|纠结)"),
         "先表示共情，还没给出办法。", "", "情绪接住了，办法还没给", "removed", 2),
        ("praise", _compile(
            r"(?:你|您)(?:其实)?已经做得(?:很棒|很好|非常棒|非常好)了?"),
         "先鼓励一句。", "", "鼓励分先给满", "removed", 2),
        ("hope-help", _compile(
            r"希望(?:以上|上述|我的|这些?)的?(?:解答|回答|内容|解释|分析|建议|信息)?(?:(?:能够?)?对[你您](?:有所?|带来一些)?(?:帮助|启发)|能够?帮到[你您](?=$|[\s" + _PUNCTUATION + r"]))"),
         "回答结束，客套收尾。", "", "客套话收尾", "removed", 2, "closing"),
        ("more-questions", _compile(
            rf"(?:{_QUESTION}[，,\s]*)?也?欢迎[你您]?随时再?(?:向我)?(?:提问|咨询|询问|追问)|"
            rf"(?:^|(?<=[。！？!?；;\r\n])){_QUESTION}(?=[。！!]|$)|祝[你您]一切顺利"),
         "邀请你下次再聊。", "", "片尾客套来了", "removed", 1, "closing"),
        ("en-question", _compile(
            r"(?a:\b)(?:that['’]s|that is|this is|what) (?:a|an) (?:(?:really|very) )?(?:great|excellent|thoughtful|insightful|interesting|good) question(?a:\b)", re.IGNORECASE),
         "先夸提问的人，还没开始作答。", "", "问题先夸一遍，答案还没上桌", "removed", 2),
        ("en-empathy", _compile(
            r"(?a:\b)i (?:completely|fully|totally|really) understand your (?:frustration|concerns?|feelings?|confusion|anxiety)(?a:\b)|(?a:\b)thank you for (?:asking|your question)(?a:\b)", re.IGNORECASE),
         "先表示共情，还没给出办法。", "", "情绪接住了，办法还没给", "removed", 2),
        ("en-closing", _compile(
            r"(?a:\b)i hope (?:this|that) helps?(?a:\b)|(?a:\b)(?:please )?feel free to (?:ask|reach out)(?: me)?(?: if you have (?:any |any more |any other |more )?(?:questions|concerns))?(?a:\b)", re.IGNORECASE),
         "回答结束，客套收尾。", "", "客套话收尾", "removed", 2, "closing"),
    ]),
    *_rules("bureaucracy", [
        ("note-that", _compile(
            r"(?:特别)?值得(?:注意|一提|指出)的是|(?:需要|有必要)(?:特别|明确|着重)?(?:指出|说明|强调|注意)的是|不可否认的是"),
         "经典的铺垫，后半句才是重点。", "", "前面在清嗓子", "removed", 2),
        ("in-a-sense", _compile(
            r"从某种(?:意义|程度)上(?:来)?(?:说|看|讲)|在很大程度上|(?:本质上|归根结底)(?:来说|而言|来看)?"),
         "加一层抽象说法。", "", "绕了一层再开口", "removed", 1),
        ("conclusion", _compile(
            r"综上所述|总而言之|综合来看|总体而言|由此可见"),
         "给后面的总结报个幕。", "", "总结前先报幕", "removed", 1),
        ("dimensions", _compile(
            r"(?:我们)?(?:可以|需要)(?:从|通过)(?:以下)?(?:几个|多个|不同的?)维度(?:来|进行)?(?:深入|系统地?|全面地?)?(?:探讨|分析|梳理)"),
         "预告分析框架，还没开始分析。", "", "先摆个分析架势", "removed", 2),
        ("obvious-intro", _compile(
            r"事实上[，, ]*(?:我们|大家)可以看到(?:的是)?"),
         "先说“大家都看到了”，事实还在后面。", "", "开头先空转一圈", "removed", 2),
        ("wordy-help", _compile(
            r"能够有效地?帮助我们"),
         "把“能帮我们”说了两遍。", "能帮我们", "一句帮忙也要加戏", "simplified", 1, "term"),
        ("feedback-loop", _compile(
            r"(?:要|需要)?多维度跟踪反馈[，, ]*(?:形成|构建)(?:反馈)?闭环"),
         "只说要跟进，没交代具体看什么。", "", "跟进两个字开了场会", "removed", 2),
        ("underlying-logic", _compile(
            r"底层逻辑"),
         "给基本思路换了个大词。", "基本思路", "基本思路也要穿西装", "simplified", 2, "term"),
        ("empower", _compile(
            r"赋能"),
         "说白了就是帮忙。", "帮助", "帮个忙说得像开大会", "simplified", 2, "term"),
        ("point-of-entry", _compile(
            r"是(?:一个)?(?:关键|核心)抓手"),
         "说的是可以从哪里入手。", "是个切入点", "一个办法也要包装", "simplified", 2, "term"),
        ("leverage", _compile(
            r"(?:核心|关键)?抓手"),
         "指的是一个具体办法。", "办法", "一个办法也要包装", "simplified", 2, "term"),
        ("loop", _compile(
            r"(?:打造|形成|构建)(?:业务|服务|管理|反馈)?闭环|闭环"),
         "意思是把事情跟到底。", "跟进到有结果", "事情办完也要取个名字", "simplified", 2, "term"),
        ("multiple-dimensions", _compile(
            r"多维度|系统性(?=地|的(?:分析|方案|梳理))"),
         "给分析加了一个很大的帽子。", "全面", "先戴顶大帽子", "simplified", 1, "term"),
        ("significant", _compile(
            r"呈现出显著的"),
         "把“明显”拉长了说。", "有明显的", "两个字拉成一串", "simplified", 1, "term"),
        ("service-apology", _compile(
            r"(?:对于|对)(?:由此|因此)?给(?:你|您)带来的(?:诸多)?不便[，, ]*(?:我们)?(?:深表歉意|深感抱歉|表示(?:诚挚的?)?歉意)|(?:我们)?对此(?:深表歉意|深感抱歉)"),
         "道歉了，还没承诺怎么处理。", "", "歉意到了，解决办法还在路上", "removed", 2, "service"),
        ("service-attention", _compile(
            r"(?:我们|我司)(?:始终|一直)?(?:高度|十分|非常)重视(?:每一位用户的声音|(?:你|您)(?:的)?(?:宝贵)?(?:反馈|意见|体验|问题))"),
         "说很重视，没给结果或日期。", "", "态度给满，日期没给", "removed", 3, "service"),
        ("service-forward", _compile(
            r"(?:我们)?已(?:经)?(?:第一时间|尽快)?(?:将|把)(?:您的|你的|该|这一)?(?:问题|意见|反馈)(?:如实)?(?:反馈|转交|上报)(?:给|至)(?:相关|有关)部门"),
         "转交了问题，处理结果还没说。", "已转交相关部门", "只说转交，没说何时办完", "simplified", 2, "status"),
        ("service-will-forward", _compile(
            r"(?:我们)?将(?:会)?(?:第一时间|尽快)?(?:将|把)(?:您的|你的|该|这一)?(?:问题|意见|反馈)(?:如实)?(?:反馈|转交|上报)(?:给|至)(?:相关|有关)部门"),
         "答应转交，事情还没办完。", "会转交相关部门", "只承诺转交", "simplified", 2, "status"),
        ("service-followup", _compile(
            r"(?:我们)?(?:将|会|将会)(?:持续|积极|密切)(?:跟进|关注)(?:此事|处理进展|后续进展|这一问题)?|(?:也)?恳请(?:你|您)(?:继续)?耐心等待"),
         "请你继续等，没有给期限。", "", "等多久，这里没写", "removed", 2, "service"),
        ("en-note", _compile(
            r"(?a:\b)it(?: is|['’]s) (?:important|worth|essential) (?:to (?:note|mention|point out)|noting|mentioning)(?: that)?(?a:\b)", re.IGNORECASE),
         "经典的铺垫，后半句才是重点。", "", "前面在清嗓子", "removed", 2),
        ("en-intro", _compile(
            r"(?a:\b)in conclusion(?a:\b)|(?a:\b)to sum up(?a:\b)|(?a:\b)let['’]s (?:dive|delve) into(?: this(?: topic)?| the details)?(?a:\b)", re.IGNORECASE),
         "给分析或总结报个幕。", "", "先摆个分析架势", "removed", 1),
        ("en-complex-issue", _compile(
            r"(?a:\b)(?:this|it)(?: is|['’]s) (?:a|an) (?:(?:complex|multifaceted|nuanced|important)(?: and |, )){0,2}(?:complex|multifaceted|nuanced) (?:topic|issue|question|matter)(?a:\b)", re.IGNORECASE),
         "说问题很复杂，还没说复杂在哪里。", "", "形容词先堆起来", "removed", 2),
        ("en-grand-words", _compile(
            r"(?a:\b)(?:multifaceted|nuanced|comprehensive)(?a:\b)", re.IGNORECASE),
         "用宽泛的形容词抬高语气。", "", "形容词先堆起来", "decoded", 1, "englishModifier"),
    ]),
    *_rules("refusal", [
        ("understand-but", _compile(
            r"虽然我(?:能|能够|完全)?理解(?:你|您)(?:的)?(?:出发点|用意|想法|好奇心|心情)[，, ]*(?:但是|但)?"),
         "先表示理解，接下来要拒绝。", "", "“我理解”之后要说不了", "removed", 2),
        ("safety-reasons", _compile(
            r"出于(?:安全|伦理|合规|隐私|道德)(?:[、和与及](?:安全|伦理|合规|隐私|道德)){0,3}(?:方面)?的?考虑"),
         "先解释为什么要划界限。", "", "拒绝之前先念理由", "removed", 3),
        ("decline", _compile(
            r"我(?:很抱歉[，, ]*(?:但)?我?)?(?:无法|不能|没法)(?:协助|帮助|提供|生成|支持)(?:你|您)?(?:完成|制作|生成|提供)?(?:(?:此类|这类|这种|这样的|这个|该)(?:内容|请求|回答|建议|帮助|操作)|此事)"),
         "礼貌拒绝，这事我不干。", "这事我帮不了", "绕了一圈，就是不接这活", "decoded", 3, "refusal"),
        ("decline-specific", _compile(
            r"(?:很抱歉[，, ]*但?)?我(?:无法|不能|没法)(?:协助|帮助)(?:你|您)?"),
         "礼貌拒绝，这事我不干。", "我不能帮你", "绕了一圈，就是不接这活", "decoded", 3, "refusal"),
        ("stay-respectful", _compile(
            r"(?:我们|大家)(?:都)?(?:应当|应该|需要)(?:秉持|保持|本着)(?:尊重|包容|理性|友善)(?:[、，和与](?:尊重|包容|理性|友善)){0,3}的态度"),
         "开始讲态度，没给处理办法。", "", "又上了一堂态度课", "removed", 2),
        ("healthy-way", _compile(
            r"(?:我)?(?:也)?(?:鼓励|倡导|建议)(?:你|您|大家)?以(?:健康|合法|积极|建设性)(?:[、和与](?:健康|合法|积极|建设性)){0,3}的方式(?:表达(?:意见|不满)|沟通|交流)?|(?:共同)?维护良好的(?:社区|社会|网络)(?:氛围|环境|秩序)"),
         "把具体请求换成原则性的劝告。", "", "把回答换成了倡议书", "removed", 2),
        ("en-safety", _compile(
            r"(?a:\b)while i understand [^,;.!?\r\n]{1,96},[ \t]*i must prioritize safety(?a:\b)|(?a:\b)(?:for (?:safety|ethical|legal) reasons|i must prioritize safety)(?a:\b)", re.IGNORECASE),
         "先解释为什么要划界限。", "", "拒绝之前先念理由", "removed", 3),
        ("en-decline", _compile(
            r"(?a:\b)(?:(?:i['’]m|i am) sorry[, ]+(?:but )?)?i (?:cannot|can['’]t) (?:assist|help)(?: (?:you )?with)?(?: (?:this|that|such)(?: (?:request|content))?)?(?a:\b)", re.IGNORECASE),
         "礼貌拒绝，这事我不干。", "这事我帮不了", "绕了一圈，就是不接这活", "decoded", 3, "refusal"),
        ("en-ethics", _compile(
            r"(?a:\b)it(?:['’]s| is) important to (?:remain|stay|be) respectful(?: and ethical)?(?a:\b)", re.IGNORECASE),
         "用原则性的劝告收尾。", "", "回答变成了倡议书", "removed", 2),
    ]),
]

# 先整句式、后短语，保留否定、可能性、数量和条件。
FILLER_RULES = [
    {"regex": _compile(r"事实上[，, ]*(?:我们|大家)可以看到(?:的是)?"), "replacement": ""},
    {"regex": _compile(r"需要进行进一步的"), "replacement": "要继续"},
    {"regex": _compile(r"能够有效地?帮助我们"), "replacement": "能帮我们"},
    {"regex": _compile(r"具有非常高的"), "replacement": "有很高的"},
    {"regex": _compile(r"在一定程度上"), "replacement": "稍微"},
    {"regex": _compile(r"(?:你|您)可以(?:先)?考虑(?:一下)?"), "gentle": "你可以考虑", "replacement": "可以考虑", "ruthless": "可以"},
    {"regex": _compile(r"(?:建议(?:你|您)|(?:你|您)可以)先"), "gentle": "建议你先", "replacement": "可以先", "ruthless": "先"},
    {"regex": _compile(r"(?:有必要|需要)对其进行"), "replacement": "要"},
    {"regex": _compile(r"(?:来)?进行一下"), "replacement": ""},
    {"regex": _compile(r"(?:在)?这个过程当中"), "replacement": "期间"},
    {"regex": _compile(r"在这种情况下"), "gentle": "在这种情况下", "replacement": "这时", "ruthless": "这时"},
    {"regex": _compile(r"从而能够|以便能够"), "replacement": "就能"},
    {"regex": _compile(r"更加地|更为地?"), "replacement": "更"},
]
