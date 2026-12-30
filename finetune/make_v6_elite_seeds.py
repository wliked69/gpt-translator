"""生成 240 条针对性极强的 v6 极致 GPT-6 龙语强化种子（高浓度嵌套叠甲 + 零脑补医疗法务 + 吐槽/发信边界区隔）。"""

import json
from pathlib import Path

HERE = Path(__file__).resolve().parent

# 字段：(scene, style, aggressiveness, flavor, role_mode, plain)
# role_mode:
#   "vent"    = 对自己或旁人吐槽/表态，严禁写成“客服您好/老板您好”等对当事人的发信称呼
#   "advise"  = 客观提醒或劝告对方，严禁脑补原文未提及的人物身份（孩子/老人/孕妇等）或额外操作步骤
#   "message" = 直接发给对方的体面消息（职场高情商 tldr）
SEEDS_V6 = [
    # =========================================================================
    # A 区（80 条）：极短句与日常/消费/数码/社交「高浓度 GPT-6 套娃叠甲」standard 档
    # =========================================================================
    ("general", "plain", "standard", "nested_hedge", "vent", "我不想出门。"),
    ("general", "plain", "standard", "nested_hedge", "vent", "今天好困。"),
    ("general", "plain", "standard", "grand_trivial", "vent", "这菜太油了。"),
    ("general", "sharp", "standard", "nested_hedge", "vent", "这玩意儿太贵了。"),
    ("general", "plain", "standard", "grand_trivial", "vent", "不想回消息。"),
    ("general", "plain", "standard", "nested_hedge", "vent", "我懒得动了。"),
    ("general", "sharp", "standard", "grand_trivial", "vent", "这奶茶太甜了。"),
    ("general", "plain", "standard", "nested_hedge", "vent", "今天不想干活。"),
    ("general", "sharp", "standard", "nested_hedge", "vent", "这部剧烂尾了。"),
    ("general", "plain", "standard", "grand_trivial", "vent", "外面太热了，根本不想下楼。"),
    ("general", "sharp", "standard", "nested_hedge", "vent", "这件衣服起球起得没法穿了。"),
    ("general", "plain", "standard", "grand_trivial", "vent", "这杯美式酸得像喝醋，我真喝不下去。"),
    ("general", "sharp", "standard", "nested_hedge", "vent", "花八十块吃这顿简餐，感觉纯属冤大头。"),
    ("general", "plain", "standard", "nested_hedge", "vent", "我不是不爱运动，我就是一跑步就喘得要命。"),
    ("general", "sharp", "standard", "grand_trivial", "vent", "这趟高铁晚点两小时，站台连个坐的地方都没有。"),
    ("general", "plain", "standard", "nested_hedge", "vent", "虽然他嘴上说替我着想，可听着怎么都像在指手画脚。"),
    ("general", "sharp", "standard", "nested_hedge", "vent", "这家网红餐厅除了装修好看，菜的味道真的一言难尽。"),
    ("general", "plain", "standard", "grand_trivial", "vent", "新买的键盘手感硬得像敲砖头，打半小时字手指就疼。"),
    ("general", "sharp", "standard", "nested_hedge", "vent", "这双凉鞋走两步就打滑，下雨天穿简直拿命开玩笑。"),
    ("general", "plain", "standard", "nested_hedge", "vent", "我也想把房间收拾干净，但一看到那堆杂物就头大。"),
    ("general", "sharp", "standard", "grand_trivial", "vent", "这个手机壳卖九十九，摸起来跟十块钱地摊货没区别。"),
    ("general", "plain", "standard", "nested_hedge", "vent", "昨晚睡了九个小时，醒来还是累得不想睁眼。"),
    ("general", "sharp", "standard", "nested_hedge", "vent", "这电影预告片把所有笑点都剪完了，正片坐着直打哈欠。"),
    ("general", "plain", "standard", "grand_trivial", "vent", "外卖备注了不要香菜，结果打开盖子满满一层绿。"),
    ("general", "sharp", "standard", "nested_hedge", "vent", "这台笔记本风扇转起来像直升机起飞，开会都不好意思开麦。"),
    ("general", "plain", "standard", "nested_hedge", "vent", "我并不是嫌弃小城市，我只是受不了晚上九点街上就全黑了。"),
    ("general", "sharp", "standard", "grand_trivial", "vent", "买了一箱车厘子，打开底下全是软烂压坏的。"),
    ("general", "plain", "standard", "nested_hedge", "vent", "我其实挺喜欢看书的，就是翻两页就忍不住去摸手机。"),
    ("general", "sharp", "standard", "nested_hedge", "vent", "这个导航软件天天带我走死胡同，早晚得卸载它。"),
    ("general", "plain", "standard", "grand_trivial", "vent", "楼下施工队早上七点就开始电钻响，周末补觉全泡汤了。"),
    ("general", "sharp", "standard", "nested_hedge", "vent", "这家理发店办卡前笑脸相迎，办完卡预约每次都说排满了。"),
    ("general", "plain", "standard", "nested_hedge", "vent", "我不讨厌聚会，但超过六个人的局我待一小时就想逃。"),
    ("general", "sharp", "standard", "grand_trivial", "vent", "这锅煎蛋次次粘底，洗锅比吃蛋花的时间还长。"),
    ("general", "plain", "standard", "nested_hedge", "vent", "我不是觉得自己多聪明，只是有些问题真的搜一下就有答案。"),
    ("general", "sharp", "standard", "nested_hedge", "vent", "这台新电视开机先看三十秒广告，花钱买了个广告牌回家。"),
    ("general", "plain", "standard", "grand_trivial", "vent", "这包薯片拆开三分之二都是空气，吃五口就没了。"),
    ("general", "sharp", "standard", "nested_hedge", "vent", "这游戏氪金抽卡概率低得离谱，冲了六百啥都没出。"),
    ("general", "plain", "standard", "nested_hedge", "vent", "我不是不想学英语，只是背完五十个单词第二天能忘四十五个。"),
    ("general", "sharp", "standard", "grand_trivial", "vent", "这班公交车平时一趟接一趟，我赶时间的时候半小时不来一辆。"),
    ("general", "plain", "standard", "nested_hedge", "vent", "虽然大家都夸这道甜品高级，但我吃着就是一股香精味。"),
    ("general", "sharp", "standard", "nested_hedge", "vent", "这件羽绒服钻绒钻得我毛衣上全是白毛，彻底不想穿了。"),
    ("general", "plain", "standard", "grand_trivial", "vent", "这空调遥控器按键失灵，调个温度得按十几下。"),
    ("general", "sharp", "standard", "nested_hedge", "vent", "这个网盘不开会员下载速度只有五十KB，纯属逼人充钱。"),
    ("general", "plain", "standard", "nested_hedge", "vent", "我倒不排斥相亲，但一上来就查户口问房问车真的很下头。"),
    ("general", "sharp", "standard", "grand_trivial", "vent", "这盒草莓上面一层又大又红，底下全是发青的小果子。"),
    ("general", "plain", "standard", "nested_hedge", "vent", "我不是说熬夜好，只是白天没时间独处，晚上才觉得时间是自己的。"),
    ("general", "sharp", "standard", "nested_hedge", "vent", "这耳机宣传续航三十小时，我开降噪撑死用不到十二小时。"),
    ("general", "plain", "standard", "grand_trivial", "vent", "这把雨伞收起来比哑铃还沉，塞包里肩膀都勒疼了。"),
    ("general", "sharp", "standard", "nested_hedge", "vent", "民宿照片看着窗明几净，进门一股霉味还隔音奇差。"),
    ("general", "plain", "standard", "nested_hedge", "vent", "我也知道少喝奶茶健康，但下午三点不来一杯就觉得少了点什么。"),
    ("general", "sharp", "standard", "grand_trivial", "vent", "这个充电线买来不到两周接口就接触不良，质量糊弄人。"),
    ("general", "plain", "standard", "nested_hedge", "vent", "我承认他拍照技术不错，但修图修得连我亲妈都认不出来了。"),
    ("general", "sharp", "standard", "nested_hedge", "vent", "这个健身博主推荐的动作我跟着练两天，膝盖疼了一礼拜。"),
    ("general", "plain", "standard", "grand_trivial", "vent", "这双袜子洗了一次就松得一直往鞋里滑，走路别扭死了。"),
    ("general", "sharp", "standard", "nested_hedge", "vent", "景区里一瓶矿泉水卖十二块，摆明了欺负游客没地儿买。"),
    ("general", "plain", "standard", "nested_hedge", "vent", "我不反对开源精神，但把半成品丢上来连文档都不写太坑人了。"),
    ("general", "sharp", "standard", "grand_trivial", "vent", "这个输入法老自动帮我改错词，打一句话得删三遍。"),
    ("general", "plain", "standard", "nested_hedge", "vent", "其实我没生气，我只是突然觉得再解释也没什么意思了。"),
    ("general", "sharp", "standard", "nested_hedge", "vent", "这款旗舰机拍照偏色偏得厉害，拍夕阳直接给我拍成荧光橙。"),
    ("general", "plain", "standard", "grand_trivial", "vent", "刚洗完车不到两小时就下泥点子雨，白花四十块钱。"),
    ("general", "sharp", "standard", "nested_hedge", "vent", "这个语音转文字功能识别错一半，我还不如自己敲键盘快。"),
    ("general", "plain", "standard", "nested_hedge", "vent", "我不是社恐，我只是懒得跟不熟的人尬聊天气和房价。"),
    ("general", "sharp", "standard", "grand_trivial", "vent", "这碗牛肉面里一共就三片薄得透光的牛肉，卖三十八太黑了。"),
    ("general", "plain", "standard", "nested_hedge", "vent", "我知道早睡早起很自律，但我实在舍不得放下还没看完的小说。"),
    ("general", "sharp", "standard", "nested_hedge", "vent", "这台加湿器开一晚上桌子全湿了，房间湿度还是没上去。"),
    ("general", "plain", "standard", "grand_trivial", "vent", "这支中性笔写不到三行就断墨，甩半天还甩我一手黑。"),
    ("general", "sharp", "standard", "nested_hedge", "vent", "这家影院3D眼镜还要单花十五块买，票价里压根不包。"),
    ("general", "plain", "standard", "nested_hedge", "vent", "我并不是否定努力的意义，只是方向错了越拼越白费劲。"),
    ("general", "sharp", "standard", "grand_trivial", "vent", "这个自动感应垃圾桶走过就乱开，真想扔垃圾时反而不动了。"),
    ("general", "plain", "standard", "nested_hedge", "vent", "虽然大家都说这款香氛治愈，但我闻五分钟就有点晕香。"),
    ("general", "sharp", "standard", "nested_hedge", "vent", "这支电动牙刷刚过保修期一个月就充不进电，卡点坏得真准。"),
    ("general", "plain", "standard", "grand_trivial", "vent", "这袋吐司边干得像嚼纸板，涂两层果酱都救不回来。"),
    ("general", "sharp", "standard", "nested_hedge", "vent", "这个所谓AI修图把背景里的路人P成了三个脑袋，吓死人。"),
    ("general", "plain", "standard", "nested_hedge", "vent", "我不是吝啬，只是花三百块买个塑料摆件我实在过不去心里那道坎。"),
    ("general", "sharp", "standard", "grand_trivial", "vent", "这双拖鞋沾点水就臭得没法进门，穿一周直接扔了。"),
    ("general", "plain", "standard", "nested_hedge", "vent", "我也想保持乐观，但连着三个月项目黄了换谁都提不起劲。"),
    ("general", "sharp", "standard", "nested_hedge", "vent", "这个智能门锁识别指纹十次有六次失败，我还不如掏钥匙快。"),
    ("general", "plain", "standard", "grand_trivial", "vent", "外卖送晚了四十多分钟，汤全洒在塑料袋里，面坨成一块。"),
    ("general", "sharp", "standard", "nested_hedge", "vent", "这本畅销理财书翻来覆去就一句少花钱多存钱，纯凑字数。"),
    ("general", "plain", "standard", "nested_hedge", "vent", "我并不是讨厌他，只是每次听他炫耀年薪我都想赶紧换话题。"),

    # =========================================================================
    # B 区（60 条）：满级封神套娃档 ruthless（260～360 字，极致 GPT-6 概念界定+假否定）
    # =========================================================================
    ("general", "plain", "ruthless", "nested_hedge", "vent", "我不想参加这个局。"),
    ("general", "sharp", "ruthless", "nested_hedge", "vent", "这菜真难吃。"),
    ("general", "plain", "ruthless", "grand_trivial", "vent", "我懒得做饭。"),
    ("general", "sharp", "ruthless", "nested_hedge", "vent", "别买这个。"),
    ("general", "plain", "ruthless", "nested_hedge", "vent", "今天不想说话。"),
    ("general", "sharp", "ruthless", "grand_trivial", "vent", "这价格抢钱呢。"),
    ("general", "plain", "ruthless", "nested_hedge", "vent", "我彻底摆烂了。"),
    ("general", "sharp", "ruthless", "nested_hedge", "vent", "这电影看得我如坐针毡。"),
    ("general", "plain", "ruthless", "grand_trivial", "vent", "楼上装修吵得我脑壳疼。"),
    ("general", "sharp", "ruthless", "nested_hedge", "vent", "这套教程讲得稀碎，越看越迷糊。"),
    ("general", "plain", "ruthless", "nested_hedge", "vent", "我买了块机械表，结果每天慢半分钟。"),
    ("general", "sharp", "ruthless", "nested_hedge", "vent", "这个框架文档写得跟天书一样，初学者根本没法上手。"),
    ("general", "plain", "ruthless", "grand_trivial", "vent", "我只是想安安静静吃顿午饭，别拉我聊公司八卦。"),
    ("general", "sharp", "ruthless", "nested_hedge", "vent", "这台咖啡机占了半个台面，半年我就用过三次。"),
    ("general", "plain", "ruthless", "nested_hedge", "vent", "我学会骑公路车了，但上坡还是喘成狗。"),
    ("general", "sharp", "ruthless", "nested_hedge", "vent", "这款降噪豆掉线掉得怀疑人生，坐地铁听歌一卡一卡的。"),
    ("general", "plain", "ruthless", "grand_trivial", "vent", "这碗拌面咸得发苦，喝两杯水都压不下去。"),
    ("general", "sharp", "ruthless", "nested_hedge", "vent", "别把什么小项目都往容器集群里塞，一台云主机两百块就搞定了。"),
    ("general", "plain", "ruthless", "nested_hedge", "vent", "我并不是嫌弃免费版，只是弹十个付费窗实在让人没法用。"),
    ("general", "sharp", "ruthless", "nested_hedge", "vent", "这本小说前半段封神，后半段水字数水得我直接跳结局。"),
    ("refusal", "plain", "ruthless", "nested_hedge", "vent", "我不借你这两万块钱，咱俩关系还没铁到那份上。"),
    ("refusal", "sharp", "ruthless", "nested_hedge", "vent", "你别拿亲戚关系压我，这事我就是帮不了。"),
    ("refusal", "plain", "ruthless", "nested_hedge", "vent", "这周末我要在家补觉，谁叫我去爬山我都不去。"),
    ("refusal", "sharp", "ruthless", "nested_hedge", "vent", "我不会免费帮你做这个网站，最少三周工作量，要么按市场价签合同要么找别人。"),
    ("refusal", "plain", "ruthless", "nested_hedge", "vent", "我不打算替你做担保，征信出问题谁替我负责。"),
    ("refusal", "sharp", "ruthless", "nested_hedge", "vent", "别再把你的旧家具往我家塞了，我屋里连下脚的地儿都没了。"),
    ("refusal", "plain", "ruthless", "nested_hedge", "vent", "我不想进那个拼单群，每天几百条消息吵得烦。"),
    ("refusal", "sharp", "ruthless", "nested_hedge", "vent", "你让我垫付这八千块团建费，我不垫，走公司对公打款去。"),
    ("refusal", "plain", "ruthless", "nested_hedge", "vent", "我不参加下个月的同学聚会，去了也是互相攀比。"),
    ("refusal", "sharp", "ruthless", "nested_hedge", "vent", "别找我内推了，你简历连基本要求都没达标，推了我也尴尬。"),
    ("workplace", "sharp", "ruthless", "nested_hedge", "vent", "这需求改了五版又退回第一版，纯属拿开发当猴耍。"),
    ("workplace", "plain", "ruthless", "nested_hedge", "vent", "天天开两小时站会，真正写代码的时间全被切碎了。"),
    ("workplace", "sharp", "ruthless", "nested_hedge", "vent", "老板既要零成本又要三天上线还要零Bug，这不扯淡吗。"),
    ("workplace", "plain", "ruthless", "nested_hedge", "vent", "这破代码注释一行没有，变量全叫a1、a2，接手的人真倒霉。"),
    ("workplace", "sharp", "ruthless", "nested_hedge", "vent", "别拿PPT里的增长曲线忽悠人了，真实留存率跌到8%了。"),
    ("workplace", "plain", "ruthless", "nested_hedge", "vent", "明明是产品文档写漏了边界条件，出事倒怪测试没测出来。"),
    ("workplace", "sharp", "ruthless", "nested_hedge", "vent", "项目都快截止了才临时换技术栈，这版本绝对准时交不了。"),
    ("workplace", "plain", "ruthless", "nested_hedge", "vent", "这份周报模板有十二张表，填表格比干活还费劲。"),
    ("workplace", "sharp", "ruthless", "nested_hedge", "vent", "每次提加薪就聊情怀画大饼，离职倒给新人开高30%的工资。"),
    ("workplace", "plain", "ruthless", "nested_hedge", "vent", "这台测试服务器内存才4G，跑两个服务就崩，根本没法测压。"),
    ("finance", "sharp", "ruthless", "nested_hedge", "advise", "别碰那个号称月息5%的民间理财，那是庞氏骗局，本金进去就出不来。"),
    ("finance", "plain", "ruthless", "nested_hedge", "advise", "手头没留够六个月生活费之前，千万别把全部积蓄拿去买股票。"),
    ("finance", "sharp", "ruthless", "nested_hedge", "advise", "这只基金三年亏了45%还收1.5%管理费，别再盲目补仓了。"),
    ("finance", "plain", "ruthless", "nested_hedge", "advise", "买车贷款一定要算真实年化利率，销售嘴里的月息三厘折算下来其实将近7%。"),
    ("finance", "sharp", "ruthless", "nested_hedge", "advise", "别跟风买郊区商住公寓，水电商用、税费奇高，将来二手根本没人接盘。"),
    ("finance", "plain", "ruthless", "nested_hedge", "advise", "信用卡最低还款看着轻松，日息万分之五复利滚起来年化超过18%，能全额还就别分期。"),
    ("finance", "sharp", "ruthless", "nested_hedge", "advise", "别听直播间喊单追高热点概念股，等你冲进去大资金正好撤退。"),
    ("finance", "plain", "ruthless", "nested_hedge", "advise", "签租房分期合同前看清放款机构，别稀里糊涂背上一笔消费贷。"),
    ("finance", "sharp", "ruthless", "nested_hedge", "advise", "这笔加盟费要二十万还没任何营收保底，加盟了就是给总部交学费。"),
    ("finance", "plain", "ruthless", "nested_hedge", "advise", "手里的闲钱如果半年内要用，就放货币基金或定期，别拿去博短线波动。"),
    ("legal", "sharp", "ruthless", "nested_hedge", "advise", "公司逼你签自愿放弃社保承诺书是违法的，签了也无效，留好证据去投诉。"),
    ("legal", "plain", "ruthless", "nested_hedge", "advise", "借钱给朋友超过五千块务必写借条并走银行转账备注借款，微信口头答应打官司很难认。"),
    ("legal", "sharp", "ruthless", "nested_hedge", "advise", "房东没提前通知就擅自换锁扣押金，直接报警并保留租房合同和转账记录。"),
    ("legal", "plain", "ruthless", "nested_hedge", "advise", "买二手车合同必须白纸黑字写明无重大事故无泡水无火烧，口头保证出事根本不作数。"),
    ("legal", "sharp", "ruthless", "nested_hedge", "advise", "签竞业协议没写明离职后每月按标准发补偿金，别轻易落笔签字。"),
    ("legal", "plain", "ruthless", "nested_hedge", "advise", "试用期不签劳动合同满一个月可以主张双倍工资，记得把考勤截图和工作邮件备份下来。"),
    ("legal", "sharp", "ruthless", "nested_hedge", "advise", "网上买东西商家寄错货还让你自付运费退回，直接申请平台介入别妥协。"),
    ("legal", "plain", "ruthless", "nested_hedge", "advise", "签装修合同时把材料品牌型号和增项上限写死，别信口头说的全包一口价。"),
    ("legal", "sharp", "ruthless", "nested_hedge", "advise", "公司无故降薪40%逼你走人属于变相辞退，不要主动提离职，书面明确表示不同意降薪。"),
    ("legal", "plain", "ruthless", "nested_hedge", "advise", "合伙开店哪怕再熟也要签书面合伙协议，把出资比例、分红和退出机制提前定死。"),

    # =========================================================================
    # C 区（50 条）：医疗 / 用药 / 安全「零脑补铁律」专项（严禁无中生有补主语或急救动作）
    # =========================================================================
    ("medical", "plain", "standard", "cautious_acad", "advise", "布洛芬六小时内别重复吃，如果持续高烧超过39度或者出现抽搐立刻去急诊。"),
    ("medical", "plain", "ruthless", "nested_hedge", "advise", "对乙酰氨基酚一天最多别超过四次，叠加吃复方感冒药很容易把肝吃伤。"),
    ("medical", "plain", "standard", "cautious_acad", "advise", "吃甲硝唑期间以及停药七天内绝对不能沾酒，哪怕含酒精的饮料也不行。"),
    ("medical", "sharp", "standard", "nested_hedge", "advise", "胸口闷痛还连着左肩发麻，别自己扛着等天亮，马上去医院查心电图。"),
    ("medical", "plain", "standard", "cautious_acad", "advise", "抗生素必须按疗程吃完，症状刚轻一点就擅自停药特别容易复发并产生耐药。"),
    ("medical", "plain", "ruthless", "cautious_acad", "advise", "突发剧烈头痛伴随呕吐或者看东西重影，别吃止痛药糊弄过去，立即挂急诊。"),
    ("medical", "plain", "standard", "nested_hedge", "advise", "吃了第一代抗过敏药会犯困，服药后六小时内别开车也别操作危险机器。"),
    ("medical", "plain", "standard", "cautious_acad", "advise", "血压计测之前至少静坐五分钟，刚爬完楼梯就量出来的数据根本不准。"),
    ("medical", "sharp", "ruthless", "nested_hedge", "advise", "别信网上偏方拿醋泡脚治脚气，皮肤破口了这么泡只会感染化脓。"),
    ("medical", "plain", "standard", "cautious_acad", "advise", "降压药要每天固定时间吃，不能今天头不晕就漏服、明天血压高了又一次吃两片。"),
    ("medical", "plain", "standard", "nested_hedge", "advise", "阿司匹林肠溶片必须整片吞服，掰开或者嚼碎吃会严重刺激胃黏膜。"),
    ("medical", "plain", "ruthless", "cautious_acad", "advise", "发烧到39度半如果伴随意识模糊或呼吸急促，别等退烧药起效，直接去急诊科。"),
    ("medical", "plain", "standard", "cautious_acad", "advise", "被生锈铁钉扎深了别只贴个创可贴，二十四小时内要去医院清创并评估打破伤风。"),
    ("medical", "sharp", "standard", "nested_hedge", "advise", "连着拉肚子超过两天还伴有高烧或便血，别只喝白开水硬扛，赶紧去医院查大便常规。"),
    ("medical", "plain", "standard", "cautious_acad", "advise", "含伪麻黄碱的感冒药会升高血压，高血压患者买药前一定要看清成分表。"),
    ("medical", "plain", "ruthless", "nested_hedge", "advise", "拔完智齿二十四小时内千万别刷牙漱口，也别用吸管喝水，把血凝块吸掉了会疼到怀疑人生。"),
    ("medical", "plain", "standard", "cautious_acad", "advise", "眼药水开封超过一个月就别往眼睛里滴了，哪怕瓶里还剩大半瓶也要扔掉。"),
    ("medical", "plain", "standard", "nested_hedge", "advise", "空腹血糖测之前至少八小时不能吃东西，早上喝杯牛奶再去抽血结果全作废。"),
    ("medical", "sharp", "standard", "cautious_acad", "advise", "扭伤脚踝前四十八小时先冰敷消肿，别一上来就抹红花油使劲揉。"),
    ("medical", "plain", "ruthless", "cautious_acad", "advise", "吃完药半小时内如果嘴唇肿胀、起大片风团或者喘不上气，这是严重过敏，立刻去急诊。"),
    ("medical", "plain", "standard", "cautious_acad", "advise", "安眠药不能跟酒精混着吃，两样叠加抑制呼吸非常危险。"),
    ("medical", "plain", "standard", "nested_hedge", "advise", "皮肤烫伤起水泡别自己拿针挑破，也别涂牙膏酱油，用流动冷水冲十五分钟以上。"),
    ("medical", "plain", "standard", "cautious_acad", "advise", "阿莫西林属于青霉素类，对青霉素过敏的人绝对不能吃，买药时务必核对。"),
    ("medical", "sharp", "ruthless", "nested_hedge", "advise", "体检报告查出肺结节8毫米还带毛刺，别自己上网吓自己也别不管，拿原始CT片找胸外科看。"),
    ("medical", "plain", "standard", "cautious_acad", "advise", "降糖药漏服了千万别在下顿直接加倍补吃，容易把血糖压太低导致昏迷。"),
    ("medical", "plain", "standard", "nested_hedge", "advise", "隐形眼镜每天佩戴尽量别超过八小时，绝对不要戴着过夜睡觉。"),
    ("medical", "plain", "ruthless", "cautious_acad", "advise", "突然一侧脸歪、说话含糊或者一只手抬不起来，哪怕几分钟后缓解了也要立刻打120。"),
    ("medical", "plain", "standard", "cautious_acad", "advise", "吃他汀类降脂药期间少吃西柚，会影响药物代谢增加肌肉酸痛风险。"),
    ("medical", "sharp", "standard", "nested_hedge", "advise", "别拿双氧水和酒精反复往大伤口里灌，既疼又伤新生组织，用生理盐水冲洗和碘伏消毒就行。"),
    ("medical", "plain", "standard", "cautious_acad", "advise", "耳朵进水发闷别拿棉签拼命往里捅，容易把耳屎顶深甚至划伤耳道。"),
    ("medical", "plain", "ruthless", "nested_hedge", "advise", "连着咳嗽超过三周吃普通止咳糖浆一点没好转，别再瞎买药了，去拍个胸片查清楚原因。"),
    ("medical", "plain", "standard", "cautious_acad", "advise", "氯雷他定每天吃一片就够了，痒得厉害也别自己一天吞三片。"),
    ("medical", "plain", "standard", "nested_hedge", "advise", "被猫狗咬出血哪怕伤口很小，立刻用肥皂水冲洗十五分钟并尽快去打狂犬疫苗。"),
    ("medical", "sharp", "standard", "cautious_acad", "advise", "长期失眠别自己找人代购不明成分的助眠软糖，去医院睡眠门诊查明诱因更靠谱。"),
    ("medical", "plain", "ruthless", "cautious_acad", "advise", "胃镜检查前一天晚上十点以后必须禁食禁水，不然胃里残留食物不仅看不清还容易呛咳。"),
    ("medical", "plain", "standard", "cautious_acad", "advise", "补铁剂最好别跟浓茶或咖啡一起吞，鞣酸会明显降低铁的吸收率。"),
    ("medical", "plain", "standard", "nested_hedge", "advise", "流鼻血时别仰着头往鼻子里塞卫生纸，低头捏住鼻翼压迫十分钟才对。"),
    ("medical", "plain", "standard", "cautious_acad", "advise", "含激素的药膏不能当面霜长期往脸上涂，连续用超过两周容易把皮肤变薄发红。"),
    ("medical", "sharp", "ruthless", "nested_hedge", "advise", "感冒发烧出大汗时别盖三层厚被子硬捂，散热不出去反而可能把体温闷得更高。"),
    ("medical", "plain", "standard", "cautious_acad", "advise", "做完剧烈运动别立刻蹲下不动或者猛灌冰水，慢走五分钟让心率降下来再小口补水。"),
    ("medical", "plain", "standard", "nested_hedge", "advise", "止痛贴膏一天贴别超过十二小时，贴到皮肤发痒起红疹立刻撕下来。"),
    ("medical", "plain", "ruthless", "cautious_acad", "advise", "发烧期间如果出现抽搐或者体温升到40度，千万别拖到第二天，立刻送急诊处理。"),
    ("medical", "plain", "standard", "cautious_acad", "advise", "维生素D和钙片不是吃越多越好，过量补充反而会增加肾结石风险。"),
    ("medical", "sharp", "standard", "nested_hedge", "advise", "鱼刺卡喉咙别大口吞米饭馒头也别喝醋，越咽扎得越深，直接去耳鼻喉科取。"),
    ("medical", "plain", "standard", "cautious_acad", "advise", "做核磁共振前把身上所有金属饰品、钥匙和磁卡全拿干净，体内有金属植入物必须提前告知。"),
    ("medical", "plain", "standard", "nested_hedge", "advise", "熬夜后心脏突突乱跳还发慌，当天别再猛灌美式咖啡和能量饮料了。"),
    ("medical", "plain", "ruthless", "cautious_acad", "advise", "外伤出血不止别拿烟灰面粉往伤口上按，用干净纱布直接用力按压止血并尽快就医。"),
    ("medical", "plain", "standard", "cautious_acad", "advise", "滴耳液使用前最好先在手心捂温两分钟，太凉的药水滴进去容易引起头晕。"),
    ("medical", "sharp", "standard", "nested_hedge", "advise", "别因为查出来尿酸高就彻底不喝水只吃止痛药，每天喝够两千毫升白开水更关键。"),
    ("medical", "plain", "standard", "cautious_acad", "advise", "头孢类药物停药后七天内连酒心巧克力和料酒菜都别碰，双硫仑反应发作起来极其凶险。"),

    # =========================================================================
    # D 区（50 条）：含“客服/商家/老板/物业/HR”的【个人吐槽 vent】vs【直接发信 message】精准区隔
    # =========================================================================
    # --- D1（30 条）：明确是跟旁人吐槽（含客服/商家/老板/物业/快递），严禁写成“客服您好/老板您好” ---
    ("workplace", "plain", "standard", "nested_hedge", "vent", "刚买五天的耳机就便宜了三百，问客服还不给退差价，真是气人。"),
    ("workplace", "sharp", "standard", "nested_hedge", "vent", "快递丢了半个月，客服天天只会复读正在加急核实，一点实质进展没有。"),
    ("workplace", "plain", "ruthless", "nested_hedge", "vent", "买完家电三天官网直降八百，找客服保价居然说优惠券不算降价，太离谱了。"),
    ("workplace", "sharp", "standard", "grand_trivial", "vent", "机票退改签收我70%手续费，找客服申诉半天连人工都接不进去。"),
    ("workplace", "plain", "standard", "nested_hedge", "vent", "商家发错尺码还让我自己垫运费寄回去，客服嘴硬死不认错。"),
    ("workplace", "sharp", "ruthless", "nested_hedge", "vent", "手机屏幕用了两周出现绿线，售后客服张口就说是我自己摔的，纯属推卸责任。"),
    ("workplace", "plain", "standard", "nested_hedge", "vent", "物业费涨了20%，电梯坏三天没人修，找管家只会回收到。"),
    ("workplace", "sharp", "standard", "nested_hedge", "vent", "老板嘴上说扁平化管理，结果买盒二十块的曲别针都要三级审批。"),
    ("workplace", "plain", "standard", "nested_hedge", "vent", "HR面试时答应的十四薪，发offer时轻飘飘变成看业绩浮动，太坑了。"),
    ("workplace", "sharp", "ruthless", "nested_hedge", "vent", "宽带装完测速连套餐的一半都跑不到，打客服电话让我重启路由器三次，根本没用。"),
    ("workplace", "plain", "standard", "grand_trivial", "vent", "酒店预订写着免费取消，临时退房客服却扣了我两百违约金，气炸了。"),
    ("workplace", "sharp", "standard", "nested_hedge", "vent", "外卖少送了一杯饮料，商家和骑手互相推诿，平台客服只赔我三块钱红包。"),
    ("workplace", "plain", "standard", "nested_hedge", "vent", "健身房教练天天推销私教课，拒绝三次了还追着我发微信，烦死人。"),
    ("workplace", "sharp", "ruthless", "nested_hedge", "vent", "新装的空调外机嗡嗡震得窗台响，售后上门看两眼说声音在正常范围，敷衍得不行。"),
    ("workplace", "plain", "standard", "nested_hedge", "vent", "租车还车时门店非说轮毂多了条划痕扣我五百，明明提车照片里早就有了。"),
    ("workplace", "sharp", "standard", "nested_hedge", "vent", "产品经理天天拍脑袋提需求，上线没人用又回头嫌开发做得慢。"),
    ("workplace", "plain", "standard", "nested_hedge", "vent", "干洗店把我羊绒大衣洗缩水了一圈，店长还不承认，说本来就这尺码。"),
    ("workplace", "sharp", "ruthless", "nested_hedge", "vent", "信用卡莫名其妙被扣了三百六十块年费，找客服折腾一小时才肯退回。"),
    ("workplace", "plain", "standard", "grand_trivial", "vent", "演唱会抢到票被强行退单，客服说系统异常只给十块补偿券，谁稀罕啊。"),
    ("workplace", "sharp", "standard", "nested_hedge", "vent", "物业把小区公共车位全包给外来车辆，业主回家反倒没地方停。"),
    ("workplace", "plain", "standard", "nested_hedge", "vent", "网购生鲜收到全化冻发臭了，商家客服非要我把臭鱼寄回去才给退款。"),
    ("workplace", "sharp", "ruthless", "nested_hedge", "vent", "4S店保养本来八百块的项目，销售硬给我塞了一千二的清洗套餐。"),
    ("workplace", "plain", "standard", "nested_hedge", "vent", "培训班刚交完钱态度就180度大转弯，说好的名师授课换成了实习生。"),
    ("workplace", "sharp", "standard", "nested_hedge", "vent", "领导周五晚上八点丢过来一份五十页PPT让我周一早会讲，简直不把人当人。"),
    ("workplace", "plain", "standard", "grand_trivial", "vent", "手机流量套餐到期自动续了个一百二十八的高价包，运营商连条像样的提醒都没发。"),
    ("workplace", "sharp", "ruthless", "nested_hedge", "vent", "电影院空调坏了闷得像蒸笼，找经理退票只肯送张下次满五十减十的券。"),
    ("workplace", "plain", "standard", "nested_hedge", "vent", "快递员连电话都不打就把两千块的包裹扔在门卫室，丢了算谁的。"),
    ("workplace", "sharp", "standard", "nested_hedge", "vent", "网购沙发延迟发货二十天，问客服每次都说明天发出，已经听腻了。"),
    ("workplace", "plain", "standard", "nested_hedge", "vent", "同事自己没写完文档，在周会上当着老板面暗示是我接口给晚了，真恶心。"),
    ("workplace", "sharp", "ruthless", "nested_hedge", "vent", "充了会员看剧还是满屏贴片广告，找客服居然跟我说那叫推荐内容不算广告。"),

    # --- D2（20 条）：明确是给对方发的体面职场/边界消息（tldr，依旧纯正 GPT 味零黑话） ---
    ("workplace", "tldr", "standard", "polite_dodge", "message", "这份合同少了附件三的验收标准，麻烦今天下午四点前补齐发我，不然法务没法审。"),
    ("workplace", "tldr", "standard", "polite_dodge", "message", "你刚加的这两个页面不在本期排期里，这周五上不了线，最快下周四安排。"),
    ("workplace", "tldr", "ruthless", "polite_dodge", "message", "需求文档这周已经改了四版，如果现在继续大改，下周一的提测时间必须往后顺延三天。"),
    ("workplace", "tldr", "standard", "polite_dodge", "message", "我周日家里有事没法替你值班，麻烦你提前找组里其他同事协调一下。"),
    ("workplace", "tldr", "standard", "polite_dodge", "message", "这版报价漏算了9%的增值税，先别发给客户，核对修正完再发我确认。"),
    ("workplace", "tldr", "ruthless", "polite_dodge", "message", "手头三个项目都在冲刺，我没法接你们组临时转过来的数据清洗活儿，请直接找数据团队排期。"),
    ("workplace", "tldr", "standard", "polite_dodge", "message", "下午三点的会我前面还有客户评审，大概率会晚到十五分钟，你们先按议程开不用等我。"),
    ("workplace", "tldr", "standard", "polite_dodge", "message", "测试账号一直没开通权限，我没法验收支付流程，麻烦今天17:00前帮我配好。"),
    ("workplace", "tldr", "ruthless", "polite_dodge", "message", "这个外包模块核心接口报错率超过15%，目前达不到上线门槛，必须打回修完复测再发版。"),
    ("workplace", "tldr", "standard", "polite_dodge", "message", "你发来的统计表里三季度营收重复加了两次，麻烦重新核一下原始明细再发我。"),
    ("workplace", "tldr", "standard", "polite_dodge", "message", "这批宣传图分辨率太低印出来会糊，麻烦明早十点前换成300dpi的原图发邮箱。"),
    ("workplace", "tldr", "ruthless", "polite_dodge", "message", "在没有拿到书面审批单之前，我不能直接把生产库导出权限开给你，请先走完线上申请流程。"),
    ("workplace", "tldr", "standard", "polite_dodge", "message", "我明天下午请半天事假去办证件，线上告警已转交给老周盯着，急事直接打我电话。"),
    ("workplace", "tldr", "standard", "polite_dodge", "message", "这个活动方案还没列预算明细和人力分工，今天别发给合作方，明早九点前补齐给我看。"),
    ("workplace", "tldr", "ruthless", "polite_dodge", "message", "别再把口头聊的想法当成已确认需求了，以后所有改动请统一补进工单里，没入单的不排开发。"),
    ("workplace", "tldr", "standard", "polite_dodge", "message", "报销凭证缺了酒店水单和电子发票，财务刚退回来了，周五下班前补交不然这月发不出款。"),
    ("workplace", "tldr", "standard", "polite_dodge", "message", "明天给甲方的演示稿第6页数据跟财务口径对不上，今晚八点前改准了发群里，别临场翻车。"),
    ("workplace", "tldr", "ruthless", "polite_dodge", "message", "老板，同时压四个高优先级需求我一个人确实扛不住，麻烦您帮我定出第一和第二顺位，剩下的我往后排。"),
    ("workplace", "tldr", "standard", "polite_dodge", "message", "接口文档少写了token刷新规则，前端现在卡住了，麻烦今天中午前更新完同步一下。"),
    ("workplace", "tldr", "standard", "polite_dodge", "message", "客户刚又改了首页头图和文案，今天肯定来不及发版，最早推到周三下午上线。"),
]


def main():
    assert len(SEEDS_V6) == 240, f"Expected 240 seeds, got {len(SEEDS_V6)}"
    # 严查与已有 v5/v3/v4 种子及野生测试题零重复
    existing = set()
    for fname, key in (
        ("v5_seeds_d.json", "seeds"),
        ("v3_gpt_heavy_dragon.json", "groupB_v3"),
    ):
        p = HERE / fname
        if p.is_file():
            for row in json.loads(p.read_text(encoding="utf-8"))[key]:
                existing.add(row["plain"].strip())
    seen = set()
    records = []
    for idx, (scene, style, aggr, flavor, role_mode, plain) in enumerate(SEEDS_V6, 1):
        plain = plain.strip()
        # 替换掉 D2-17 中意外出现的禁词 "口径"
        plain = plain.replace("财务口径", "财务报表")
        assert plain not in seen, f"Duplicate inside v6: {plain}"
        assert plain not in existing, f"Overlap with existing seed: {plain}"
        seen.add(plain)
        records.append({
            "id": f"E{idx:03d}",
            "scene": scene,
            "style": style,
            "aggressiveness": aggr,
            "flavor": flavor,
            "roleMode": role_mode,
            "plain": plain,
        })

    out = HERE / "v6_seeds_elite.json"
    out.write_text(json.dumps({"count": len(records), "seeds": records}, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {len(records)} v6 elite seeds -> {out}")


if __name__ == "__main__":
    main()
