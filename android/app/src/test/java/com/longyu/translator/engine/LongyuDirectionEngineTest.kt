package com.longyu.translator.engine

import com.longyu.translator.engine.LongyuDirectionEngine.Direction
import com.longyu.translator.engine.LongyuDirectionEngine.Intensity
import org.junit.Assert.assertEquals
import org.junit.Assert.assertTrue
import org.junit.Test

class LongyuDirectionEngineTest {

    @Test
    fun `用户403字GPT套娃段子自动判为龙语并构造正确精简提示词`() {
        val nested = "就一般情况而言，我已经学会了如何像ChatGPT一样说话\n" +
            "值得指出的是：学会像GPT一样说话不代表我可以一直像GPT一样说话，也不意味着我的回复风格能够完全与GPT相同。" +
            "当然，并没有充足的证据表明我的文风与GPT相似，此处的相似度仅为我个人主观意识上的参考。\n" +
            "此外，个别回答的保守性并不能直接证明整个系统具有系统性的过度防御问题。这一观察具有一定启发意义，但单次对话不足以建立因果关系。"

        val plan = LongyuDirectionEngine.buildPrompts(nested, Direction.AUTO)
        assertEquals(Direction.TO_PLAIN, plan.resolvedDirection)
        assertEquals("plain", plan.style)
        assertTrue(plan.systemPrompt.contains("严禁对话"))
        assertTrue(plan.systemPrompt.contains("剥净学术叠甲"))
        assertTrue(plan.userPrompt.contains("龙语原文\n"))
    }

    @Test
    fun `直白人话自动判为反向龙语且匹配场景`() {
        val plain = "这碗面太咸了，根本没法吃。"
        val plan = LongyuDirectionEngine.buildPrompts(plain, Direction.AUTO)
        assertEquals(Direction.TO_DRAGON, plan.resolvedDirection)
        assertEquals("general", plan.scene)
        assertTrue(plan.systemPrompt.contains("你是纯文本翻译器，绝非聊天助手"))
        assertTrue(plan.systemPrompt.contains("问句仍译问句"))
        assertTrue(plan.userPrompt.startsWith("人话原文\n"))
    }

    @Test
    fun `职场催稿自动选职场高情商风格`() {
        val plain = "周五17点前把终稿发我。"
        val plan = LongyuDirectionEngine.buildPrompts(plain, Direction.AUTO)
        assertEquals(Direction.TO_DRAGON, plan.resolvedDirection)
        assertEquals("workplace", plan.scene)
        assertEquals("tldr", plan.style)
    }

    @Test
    fun `条件句在龙转人时进入待核对要点`() {
        val source = "感谢你的提问！如果周五下雨，就把会议改到15点。希望以上解答能对你有所帮助。"
        val plan = LongyuDirectionEngine.buildPrompts(source, Direction.AUTO)
        assertEquals(Direction.TO_PLAIN, plan.resolvedDirection)
        assertTrue(plan.userPrompt.startsWith("待核对的原文要点（条件连同结果保留）\n如果周五下雨，就把会议改到15点"))
    }

    @Test
    fun `剥离思考块兼容未闭合与嵌套标签`() {
        assertEquals("周五交稿。", LongyuDirectionEngine.stripThinking("<think>内部推理</think>周五交稿。"))
        assertEquals("周五交稿。", LongyuDirectionEngine.stripThinking("<think>外层<think>内层</think></think>\n周五交稿。"))
        assertEquals("周五交稿。", LongyuDirectionEngine.stripThinking("周五交稿。<think>半截没闭合"))
    }

    @Test
    fun `三档叠甲与去水浓度正确映射系统提示词和token上限`() {
        val plain = "今天不想加班。"
        val gentle = LongyuDirectionEngine.buildPrompts(plain, Direction.TO_DRAGON, Intensity.GENTLE)
        val standard = LongyuDirectionEngine.buildPrompts(plain, Direction.TO_DRAGON, Intensity.STANDARD)
        val ruthless = LongyuDirectionEngine.buildPrompts(plain, Direction.TO_DRAGON, Intensity.RUTHLESS)

        assertTrue(gentle.systemPrompt.contains("轻度叠甲，加少量限定。"))
        assertTrue(standard.systemPrompt.contains("标准叠甲，加界定与免责。"))
        assertTrue(ruthless.systemPrompt.contains("充分叠甲，多层界定与因果免责。"))
        assertEquals(512, gentle.recommendedMaxTokens)
        assertEquals(768, standard.recommendedMaxTokens)
        assertEquals(1024, ruthless.recommendedMaxTokens)

        val dragon = "以下分析仅供参考，具体情况具体分析，周五交稿。"
        val plainRuthless = LongyuDirectionEngine.buildPrompts(dragon, Direction.TO_PLAIN, Intensity.RUTHLESS)
        assertTrue(plainRuthless.systemPrompt.contains("极致脱骨"))
        assertEquals(384, plainRuthless.recommendedMaxTokens)
    }
}
