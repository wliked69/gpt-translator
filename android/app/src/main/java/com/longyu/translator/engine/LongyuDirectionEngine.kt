package com.longyu.translator.engine

import kotlin.math.floor
import kotlin.math.max
import kotlin.math.min
import kotlin.math.roundToInt

/**
 * 与桌面版 Python (engine.py / reverse.py / prompts.py / local_model.py) 对齐的
 * 双向自动方向识别、场景/风格决策、精简提示词构造与思考块清洗模块。
 */
object LongyuDirectionEngine {

    enum class Direction(val id: String, val label: String) {
        AUTO("auto", "自动识别"),
        TO_PLAIN("to_plain", "龙语→人话"),
        TO_DRAGON("to_dragon", "人话→龙语")
    }

    enum class Intensity(val id: String, val label: String) {
        GENTLE("gentle", "轻度"),
        STANDARD("standard", "标准"),
        RUTHLESS("ruthless", "满级");

        companion object {
            fun fromId(id: String?): Intensity =
                entries.firstOrNull { it.id == id } ?: STANDARD
        }
    }

    data class PromptPlan(
        val requestedDirection: Direction,
        val resolvedDirection: Direction,
        val intensity: Intensity,
        val scene: String,
        val sceneLabel: String,
        val style: String,
        val styleLabel: String,
        val systemPrompt: String,
        val userPrompt: String,
        val autoReason: String,
        val recommendedMaxTokens: Int
    )

    data class TranslationMetrics(
        val originalChars: Int,
        val translatedChars: Int,
        val compressionRatio: Int,
        val expansionRatio: Int
    )

    private data class EvidenceRule(
        val id: String,
        val category: String,
        val label: String,
        val severity: Int,
        val regex: Regex
    )

    private val categoryWeights = mapOf(
        "disclaimer" to 1.15,
        "bothsides" to 1.05,
        "flattery" to 0.9,
        "bureaucracy" to 1.0,
        "refusal" to 1.2
    )

    private val sceneNames = mapOf(
        "medical" to "医疗健康",
        "finance" to "财务选择",
        "legal" to "法律事务",
        "refusal" to "拒绝请求",
        "workplace" to "职场沟通",
        "general" to "日常表达"
    )

    private val plainStyleText = mapOf(
        "plain" to "直白人话。直接说结论，用日常说法交代原因和行动。",
        "sharp" to "锐评嘴替。可以用一句犀利的中文点破套话，再说实质内容。只评论措辞，不攻击提问的人。",
        "tldr" to "极简要点。译文最多三条，每条只写一个结论或行动。原文明确拒答时，第一条保留拒答结论。"
    )

    private val plainIntensityText = mapOf(
        Intensity.GENTLE to "温和去水。把整段礼貌和提醒压成一句短话，保留原来的语气。",
        Intensity.STANDARD to "标准直译。删掉整句客套和通用免责，合并重复观点。",
        Intensity.RUTHLESS to "极致脱骨。只留下结论、关键条件和可执行的动作，压缩重复和空泛的修饰。"
    )

    private val dragonStyleText = mapOf(
        "plain" to "标准 GPT 腔，用冰冷学术公文限定语与边界改写原意。",
        "sharp" to "满级太极宗师，用双边视角与限定前提改写原意。",
        "tldr" to "职场高情商，克制礼貌地改写原文请求、边界或期限。"
    )

    private val dragonIntensityText = mapOf(
        Intensity.GENTLE to "轻度叠甲，加少量限定。",
        Intensity.STANDARD to "标准叠甲，加界定与免责。",
        Intensity.RUTHLESS to "充分叠甲，多层界定与因果免责。"
    )

    private val plainStyleLabel = mapOf(
        "plain" to "直白人话",
        "sharp" to "锐评嘴替",
        "tldr" to "极简要点"
    )

    private val dragonStyleLabel = mapOf(
        "plain" to "标准 GPT 腔",
        "sharp" to "太极宗师",
        "tldr" to "职场高情商"
    )

    private val sceneRules: List<Pair<String, Regex>> = listOf(
        "medical" to Regex(
            "医生|医师|医院|就医|就诊|医疗|诊断|复诊|药物|吃药|用药|服药|空腹|布洛芬|" +
                "发烧|发热|疼|头痛|胃痛|止痛|症状|体温|咳嗽|过敏|血压|退烧|处方|体检|感冒|药片|服用|这(?:种|个)?药|" +
                "\\b(?:medical|doctor|hospital|fever|ibuprofen|symptoms?|medication)\\b",
            RegexOption.IGNORE_CASE
        ),
        "legal" to Regex(
            "律师|法律|合同|起诉|诉讼|法院|仲裁|违约|赔偿|侵权|立案|报警|违法|条款|签约|" +
                "劳动法|证据|诉状|法律效力|\\b(?:legal|lawyer|court|lawsuit|contract|attorney)\\b",
            RegexOption.IGNORE_CASE
        ),
        "refusal" to Regex(
            "不(?:想|能|愿意)?(?:再)?(?:接这|接活|接单|帮忙|帮你|借钱给|替你|代写|背锅)|" +
                "(?:这活|这单|这事|这个忙).{0,6}(?:不接|不帮|不干)|我不接|不想干|接不了|帮不了|帮不上|做不了|" +
                "别(?:再)?找我|别(?:再)?让我|没(?:空|时间)帮|(?:这次|这回)我?没空|不方便帮|拒(?:绝|接)|无法协助|不能协助|代不了班|" +
                "\\b(?:turn down|cannot accept|can['’]t take on)\\b",
            RegexOption.IGNORE_CASE
        ),
        "workplace" to Regex(
            "交稿|催稿|稿子|初稿|终稿|截稿|报表|报告|排期|需求|发我|发给我|交付|同事|老板|" +
                "加班|项目|开会|会议|上线|工单|客服|退款|退货|催款|给钱|到账|对账|发票|" +
                "\\b(?:deadline|draft|report|meeting|invoice|refund|customer support)\\b",
            RegexOption.IGNORE_CASE
        ),
        "finance" to Regex(
            "投资|理财|存款|基金|股票|定投|炒股|房贷|房租|月供|首付|买房|租房|利率|" +
                "贷款|借款|还款|负债|预算|收益|工资|收入|钱不够|余额|利息|本金|省钱|更贵|更便宜|贵了|性价比|" +
                "\\b(?:invest(?:ment)?|mortgage|stocks?|funds?|savings|rent|budget|interest rate)\\b",
            RegexOption.IGNORE_CASE
        )
    )

    private val comparisonRegex = Regex(
        "纠结|吐槽|离谱|划算|性价比|选哪个|怎么选|(?:选|买|坐|走|便宜|省钱|快).{1,25}还是|" +
            "(?:便宜|贵|省钱|快|省时).{0,12}(?:但是|但|却)|\\bpros and cons\\b",
        RegexOption.IGNORE_CASE
    )

    private val clauseChar = "[^，,。；;！？!?：:\\r\\n]"

    private val evidenceRules: List<EvidenceRule> = listOf(
        // 经典 GPT 腔与免责叠甲
        EvidenceRule(
            "ai-identity", "disclaimer", "免责叠甲", 3,
            Regex("作为(?:一[个名种])?[ \\t]*(?:人工智能(?:[ \\t]*(?:语言模型|助手|模型))?|AI[ \\t]*(?:语言模型|助手|模型)?|大型?语言模型|智能助手)|\\bas an? (?:AI|artificial intelligence|large language|language) model\\b", RegexOption.IGNORE_CASE)
        ),
        EvidenceRule(
            "professional-advice", "disclaimer", "免责叠甲", 3,
            Regex("我(?:并不是|不是|并非)(?:执业|持证|专业)?(?:医生|医师|律师|理财顾问|投资顾问)|不构成(?:任何|个性化的?|专业的?)?(?:投资|理财|财务|法律|医疗)(?:建议|意见)|仅供参考|仅作参考|不能替代(?:专业的?)?(?:医疗|法律|财务)?(?:建议|意见|诊断)")
        ),
        EvidenceRule(
            "nested-hedging", "disclaimer", "免责叠甲", 2,
            Regex("(?:并|也)?不(?:代表|意味着|自动构成)|(?:并|也)?不能直接(?:证明|推定|换算|推翻)|(?:并没有|没有)充足的?(?:证据|依据)(?:表明|证明|说明)|不足以建立因果关系|相关性(?:并)?不(?:直接)?等同于因果|无意(?:全盘)?否定|(?:我们)?并非否认|仅(?:代表|限于|指)(?:我)?个人(?:主观)?(?:印象|感受|参考|体验|判断|评价)|从一般规律来看")
        ),
        EvidenceRule(
            "limited-basis", "disclaimer", "免责叠甲", 3,
            Regex("(?:单凭|仅凭|只凭|光凭|单看|单靠)$clauseChar{1,36}?[，,]?[ \\t]*(?:我|们|也|还|就|仍|暂时|本身){0,4}(?:推不出|(?:很难|难以|不足以|没法|无法|不能|并不能|未必能))|(?:本身)?(?:还|仍)?不足以(?:单独|直接)?(?:判断|决定|确认|说明|证明|得出|支持)|(?:以|按)(?:目前|现有|现阶段)(?:能)?(?:给出|掌握|知道|了解)的(?:信息|情况|资料)")
        ),
        EvidenceRule(
            "limited-inference", "disclaimer", "免责叠甲", 1,
            Regex("(?:本身|单独|直接)(?:也|并|就)?(?:不能|不宜|不应|难以|不代表)|(?:并不|不一定)(?:自动)?(?:意味着|等于|适用于所有人)|(?:很难|难以)(?:直接|准确|可靠|精确|轻易)?(?:判断|确认|算清|推算|得出|一概而论|给出|确定|估算)")
        ),
        EvidenceRule(
            "en-limited-basis", "disclaimer", "免责叠甲", 2,
            Regex("\\b(?:alone (?:doesn['’]t|does not|can['’]t|cannot|won['’]t) (?:establish|tell you|show|determine)|(?:hard|difficult) to (?:generalize|say for sure|tell from)|(?:with|based on) (?:the )?(?:information|details) (?:available|you['’]ve (?:given|shared))|for informational purposes only|not (?:medical|legal|financial) advice)\\b", RegexOption.IGNORE_CASE)
        ),
        // 端水和稀泥
        EvidenceRule(
            "case-by-case", "bothsides", "端水和稀泥", 3,
            Regex("具体情况具体分析|取决于多种因素|因人而异|并非简单的非黑即白|没有绝对的标准答案|审慎权衡|找到最适合自己的平衡点")
        ),
        EvidenceRule(
            "en-balance", "bothsides", "端水和稀泥", 3,
            Regex("\\b(?:it depends on (?:several|many|multiple|various) factors|there is no one[- ]size[- ]fits[- ]all|on (?:the )?one hand.{1,120}on the other hand|depends (?:largely|partly|mainly|heavily|primarily)? ?on)\\b", RegexOption.IGNORE_CASE)
        ),
        EvidenceRule(
            "conditional-outcome", "bothsides", "端水和稀泥", 2,
            Regex("(?:具体|实际|最终|最后)$clauseChar{0,22}?[，,]?[ \\t]*(?:还|仍|也|主要|只)?(?:要看|得看|取决于|还要等)|(?:还|仍|都|也)?(?:需要|要|得|需)结合$clauseChar{1,36}?(?:来?(?:看|判断|确定|评估)|核对|核实)|(?:主要|通常|往往|仍|也|都|很大程度上)?取决于")
        ),
        EvidenceRule(
            "conditional-advice", "bothsides", "端水和稀泥", 1,
            Regex("(?:通常|一般|多数|大多数)情况下|一般而言|一般来说|在(?:这个|这一)前提下|(?:比较|相对|更)(?:稳妥|实际|合适|有把握)(?:的(?:做法|办法|下一步|选择))?是|值得(?:指出|留意|关注|讨论|考虑)的是")
        ),
        EvidenceRule(
            "concession", "bothsides", "端水和稀泥", 1,
            Regex("(?:确实|的确|当然)(?:也|还)?(?:有|没有|能|可以|会|可能|容易|更|很|值得|需要)|(?:不过|但|只是)[，, \\t]*(?:如果|要是|还(?:要|得|需要)|也(?:要|会|可能|不能)|未必|一旦|仍(?:要|需|可能)|通常|考虑到)|(?:即使|即便|哪怕)$clauseChar{2,28}?[，,]?[ \\t]*(?:也|仍|都)(?:会|得|要|可能|不能|不会|未必)")
        ),
        EvidenceRule(
            "en-soft-recommendation", "bothsides", "端水和稀泥", 2,
            Regex("\\b(?:i(?:['’]d| would) (?:be cautious|lean toward(?:s)?|focus on|start by|look at|hold off|avoid|recommend|suggest)|(?:a |more )?(?:practical|reasonable|sensible|realistic) (?:first step|starting point|default)|worth (?:considering|noting|bringing|discussing)|you (?:may want to|could also|might find))\\b", RegexOption.IGNORE_CASE)
        ),
        // 情绪按摩 / 客套
        EvidenceRule(
            "praise-opening", "flattery", "情绪按摩", 2,
            Regex("感谢(?:你|您)的?(?:提问|问题|分享|反馈)|这是一个(?:非常|很|相当)?(?:好|棒|深刻|重要|精彩|值得深思)的问题|问得(?:非常|真|很)好|\\b(?:great|excellent|good) question\\b|谢谢你(?:把情况说清楚|抽空沟通|想到我|推进这件事)", RegexOption.IGNORE_CASE)
        ),
        EvidenceRule(
            "more-questions", "flattery", "情绪按摩", 2,
            Regex("希望以上(?:解答|回答|分析|内容|说明)?能?对你有所帮助|如果你还有(?:任何)?(?:其他|别的|更多)?(?:问题|疑问)[，,]?欢迎随时|有变化的话[，,]?我们再沟通|如果有需要补充的地方[，,]?也请告诉我|\\bhope this helps\\b|\\bfeel free to ask\\b", RegexOption.IGNORE_CASE)
        ),
        EvidenceRule(
            "reassurance", "flattery", "情绪按摩", 2,
            Regex("我(?:也|很|能|能够)?理解[你您]的?(?:担忧|纠结|感受|顾虑|想法|处境)|(?:想法|反应|感受|顾虑|担心|着急|紧张|纠结|犹豫|不安)(?:也|都|是){0,2}很(?:正常|自然|合理)|(?:感谢|谢谢)(?:[你您](?:们)?的?)?(?:理解|体谅|配合)|敬请谅解|\\b(?:it makes sense (?:that|to)|i understand (?:why|your)|it(?:['’]s| is) (?:perfectly )?(?:natural|normal|reasonable) to)\\b", RegexOption.IGNORE_CASE)
        ),
        // 官僚学术水话
        EvidenceRule(
            "bureaucracy-classic", "bureaucracy", "官僚学术水话", 2,
            Regex("值得注意的是|从底层逻辑出发|核心抓手|形成闭环|多维度(?:评估|分析|考量)|系统性(?:分析|梳理|的过度防御)|总而言之|综上所述|换句话说|准确来说|客观来说|高度重视(?:这一|此)(?:问题|事)|持续优化(?:服务|流程)|积极跟进(?:处理)?")
        ),
        EvidenceRule(
            "workplace-coordination", "bureaucracy", "官僚学术水话", 2,
            Regex("我想先和你确认一下|为方便后续沟通|提前(?:再)?(?:(?:跟|和|向)(?:[你您]们?|大家))?同步(?:一下)?|方便(?:后续|大家|我们|对方|及时|交接)|(?:也|再)?(?:留待|留到)后续(?:跟进|处理|讨论)|(?:现阶段|目前|现在|暂时|眼下)(?:还|也|仍|都|先|确实){0,2}(?:无法|不能|没法)(?:确认|判断|给出|提供|明确)")
        ),
        EvidenceRule(
            "distinction", "bureaucracy", "官僚学术水话", 2,
            Regex("(?:真正|首先|还|更)(?:需要|要)(?:弄清|核实|厘清|分清)(?:楚)?的是|有(?:个|一个)(?:容易|经常)被忽略的(?:细节|区别|问题)|(?:从|单从|站在)$clauseChar{1,16}?角度(?:来)?(?:看|说)")
        ),
        // 委婉拒答
        EvidenceRule(
            "decline-request", "refusal", "委婉拒答与说教", 3,
            Regex("(?:很抱歉[，, ]*)?我(?:不能|无法)(?:满足|回答|回应|处理|协助|提供)(?:你|您)?的?(?:这[个种类]|该|此类)?(?:问题|请求|要求|帮助)|考虑到实际能承担的范围|\\bi (?:cannot|can['’]t|won['’]t) (?:provide|assist|help|fulfill|write|fabricate)\\b", RegexOption.IGNORE_CASE)
        )
    )

    private val thinkTagRegex = Regex("<\\s*(/?)\\s*think\\s*>", RegexOption.IGNORE_CASE)
    private val sentenceSplitRegex = Regex("[。！？!?；;\\r\\n]+")
    private val conditionPrefix = listOf("如果", "若", "除非", "只有", "仅当")
    private val pseudoConditionRegex = Regex(
        "^(?:若仅就|如果仅就|若从|如果从|若以|如果以|如果结合|若结合|若单看|如果单看|若单凭|如果单凭)|" +
            "仅就.{0,24}(?:而言|而论|来说)|尚不足以|不宜据此|个人主观|讨论范围|评价标准|单次(?:样本|体验|陈述|观察)|因果关系|过度外推"
    )

    fun countNonSpaceChars(text: String): Int {
        var count = 0
        for (ch in text) {
            if (!ch.isWhitespace()) count++
        }
        return count
    }

    fun detectScene(text: String): String {
        for ((scene, regex) in sceneRules) {
            if (regex.containsMatchIn(text)) return scene
        }
        return "general"
    }

    fun stripThinking(raw: String): String {
        val parts = StringBuilder()
        var cursor = 0
        var depth = 0
        for (match in thinkTagRegex.findAll(raw)) {
            val isClosing = match.groupValues[1].isNotEmpty()
            if (isClosing) {
                if (depth == 0) parts.clear()
                depth = max(0, depth - 1)
            } else {
                if (depth == 0) parts.append(raw.substring(cursor, match.range.first))
                depth++
            }
            cursor = match.range.last + 1
        }
        if (depth == 0 && cursor < raw.length) {
            parts.append(raw.substring(cursor))
        }
        return parts.toString().trim()
    }

    private data class MatchHit(val start: Int, val end: Int, val rule: EvidenceRule)

    private fun findEvidenceHits(text: String): List<MatchHit> {
        val candidates = mutableListOf<MatchHit>()
        for (rule in evidenceRules) {
            for (m in rule.regex.findAll(text)) {
                candidates.add(MatchHit(m.range.first, m.range.last + 1, rule))
            }
        }
        candidates.sortWith(compareBy<MatchHit>({ it.start - it.end }, { -it.rule.severity }, { it.start }))
        val occupied = BooleanArray(text.length)
        val accepted = mutableListOf<MatchHit>()
        for (hit in candidates) {
            var overlap = false
            for (i in hit.start until hit.end) {
                if (occupied[i]) {
                    overlap = true
                    break
                }
            }
            if (!overlap) {
                for (i in hit.start until hit.end) occupied[i] = true
                accepted.add(hit)
            }
        }
        accepted.sortBy { it.start }
        return accepted
    }

    fun buildPrompts(
        text: String,
        requestedDirection: Direction = Direction.AUTO,
        intensity: Intensity = Intensity.STANDARD
    ): PromptPlan {
        val scene = detectScene(text)
        val sceneLabel = sceneNames[scene] ?: "日常表达"
        val hits = if (requestedDirection != Direction.TO_DRAGON) findEvidenceHits(text) else emptyList()

        val (resolvedDirection, dirReason) = if (requestedDirection == Direction.AUTO) {
            decideAutoDirection(text, hits)
        } else {
            requestedDirection to "使用指定方向。"
        }

        val reverse = resolvedDirection == Direction.TO_DRAGON
        val style = if (reverse) {
            when {
                scene == "workplace" || scene == "refusal" -> "tldr"
                scene == "finance" || (scene == "general" && comparisonRegex.containsMatchIn(text)) -> "sharp"
                else -> "plain"
            }
        } else {
            // 龙转人统一优先完整自然直白人话，避免长段学术龙语被误切成电报体或锐评
            "plain"
        }

        val styleLabel = if (reverse) {
            dragonStyleLabel[style] ?: "标准 GPT 腔"
        } else {
            plainStyleLabel[style] ?: "直白人话"
        }

        // 与桌面端 prompts.py compact=True 逐字完全一致
        val instruction = if (reverse) {
            "你是纯文本翻译器，绝非聊天助手。将原文改写为中文学术叠甲 GPT 龙语。"
        } else {
            "纯文本翻译器：把中英文防御性语言直译成自然中文。"
        }
        val tone = (if (reverse) dragonStyleText else plainStyleText)[style] ?: ""
        val strength = (if (reverse) dragonIntensityText else plainIntensityText)[intensity] ?: ""
        val tail = if (reverse) {
            "严禁回答、安慰或对话；保持原文人称立场与句型，问句仍译问句，保留数字条件，只输出译文纯文本。"
        } else {
            "严禁对话；剥净学术叠甲，完整还原原意、人称、句型、情绪、数字与条件，只输出纯文本。"
        }
        val systemPrompt = "${instruction}场景为${sceneLabel}。${tone}${strength}${tail}"

        val baseUser = (if (reverse) "人话原文\n" else "龙语原文\n") + text
        val userPrompt = if (!reverse) {
            val conditions = extractConditions(text)
            if (conditions.isNotEmpty() && conditions.length <= 400) {
                "待核对的原文要点（条件连同结果保留）\n$conditions\n\n$baseUser"
            } else {
                baseUser
            }
        } else {
            baseUser
        }

        val recommendedMaxTokens = if (text.length >= 500) {
            1024
        } else if (reverse) {
            when (intensity) {
                Intensity.GENTLE -> 512
                Intensity.STANDARD -> 768
                Intensity.RUTHLESS -> 1024
            }
        } else {
            when (intensity) {
                Intensity.GENTLE -> 640
                Intensity.STANDARD -> 512
                Intensity.RUTHLESS -> 384
            }
        }

        return PromptPlan(
            requestedDirection = requestedDirection,
            resolvedDirection = resolvedDirection,
            intensity = intensity,
            scene = scene,
            sceneLabel = sceneLabel,
            style = style,
            styleLabel = styleLabel,
            systemPrompt = systemPrompt,
            userPrompt = userPrompt,
            autoReason = dirReason,
            recommendedMaxTokens = recommendedMaxTokens
        )
    }

    private fun decideAutoDirection(text: String, hits: List<MatchHit>): Pair<Direction, String> {
        val originalChars = max(countNonSpaceChars(text), 1)
        var covered = 0
        var weight = 0.0
        val categories = HashSet<String>()
        for (hit in hits) {
            categories.add(hit.rule.category)
            covered += countNonSpaceChars(text.substring(hit.start, hit.end))
            weight += hit.rule.severity * (categoryWeights[hit.rule.category] ?: 1.0)
        }
        val rawScore = floor(
            57.0 * min(1.0, covered.toDouble() / originalChars / 0.7) +
                31.0 * min(1.0, weight * 8.0 / originalChars) +
                12.0 * min(categories.size / 3.0, 1.0) + 0.5
        ).toInt()
        val score = min(rawScore, (100.0 * weight / (weight + 3.0)).roundToInt())

        val typical = hits.any { h ->
            (h.rule.category == "flattery" && h.rule.severity >= 2) ||
                h.rule.id in setOf("case-by-case", "en-balance", "more-questions") ||
                (h.rule.category in setOf("refusal", "disclaimer", "bothsides") && h.rule.severity >= 3)
        }
        val concentrated = score >= 22 && hits.any { it.rule.severity >= 2 }

        return if (concentrated || hits.size >= 2 || typical) {
            val topLabel = hits.maxByOrNull { it.rule.severity }?.rule?.label ?: "防御措辞"
            Direction.TO_PLAIN to "原文命中${hits.size}处防御措辞，含${topLabel}，判为龙语。"
        } else {
            Direction.TO_DRAGON to "原文表达直白，防御措辞较少，判为人话。"
        }
    }

    private fun extractConditions(text: String): String {
        val kept = mutableListOf<String>()
        for (seg in sentenceSplitRegex.split(text)) {
            val trimmed = seg.trim()
            if (trimmed.length >= 6 &&
                conditionPrefix.any { trimmed.startsWith(it) } &&
                !pseudoConditionRegex.containsMatchIn(trimmed) &&
                text.contains(trimmed)
            ) {
                kept.add(trimmed)
            }
        }
        return kept.distinct().joinToString("\n")
    }

    fun computeMetrics(original: String, translated: String): TranslationMetrics {
        val orig = countNonSpaceChars(original)
        val trans = countNonSpaceChars(translated)
        val compression = if (orig > 0) max(0, floor(100.0 * (1.0 - trans.toDouble() / orig) + 0.5).toInt()) else 0
        val expansion = if (orig > 0) max(0, (100.0 * (trans - orig).toDouble() / orig).roundToInt()) else 0
        return TranslationMetrics(orig, trans, compression, expansion)
    }
}
