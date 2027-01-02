"""用 Codex (gpt-6.2-astra) 生成 v8 专项【高保真往返闭环 (人→龙→人) + 多细节长段脱水】120 条黄金语料。

核心目标：
1. 100 条双向纯血学术叠甲对照样本（A 复合多句吐槽 30 + B 多数字硬条件指令 25 + C 复杂问句/选择问 20 + E 三档浓度梯度 25），
   要求「人转龙」100% 零对话、零脑补、冰冷学术叠甲，同时完整保留原句所有分句、主体、情绪、数字和条件；
   反过来做「龙转人」时能一刀剥净学术套壳、几乎无损还原原话全意！
2. 20 条 D 组【真实长段龙语（含 300～500 字中文嵌套套娃与英文防御长段）→ 完整自然高保真人话】正向专用样本，
   根治模型在长段龙转人时“砍丢后半段 / 砍丢数字 / 压成干瘪电报体”的毛病！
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
)
from finetune.upgrade_v7_pure_translator import ANTI_EXEC_FORBIDDEN, DIALOGUE_FORBIDDEN


def parse_items_json(raw_text):
    text = (raw_text or "").strip()
    fence = re.search(r"```(?:json)?\s*\n(.*?)\n```", text, re.S | re.I)
    if fence:
        text = fence.group(1).strip()
    start = text.find("{")
    end = text.rfind("}")
    if start >= 0 and end > start:
        text = text[start:end + 1]
    data = json.loads(text)
    if isinstance(data, dict) and isinstance(data.get("items"), list):
        return data["items"]
    raise ValueError("JSON 结构缺少 items 列表")

OUT_JSON = HERE / "v8_roundtrip_dragon.json"
CACHE_DIR = HERE / ".cache" / "v8_roundtrip_batches"

ACADEMIC_RESIDUE_RE = re.compile(
    r"就一般情况而言|值得指出的是|此处所(?:说|称)|尚不足以|不宜据此|过度外推|主观参考|"
    r"系统性(?:问题|偏差)|因果关系|适用边界|单次(?:样本|体验|陈述|询问|观察)|"
    r"在严格限定|就当前具体情形而言|仅供参考|不能替代专业|总体而言"
)

# 100 条双向高保真往返闭环种子（覆盖复杂多分句、多数字条件、复杂问句、三档梯度）
ROUNDTRIP_BI_SPECS = [
    # === A. 复合多分句日常吐槽与口语（30 条，含转折、程度、双动作/双对象）===
    ("V8_A01", "general", "plain", "standard", "vent", "这家外卖分量少了一半还晚到四十分钟，汤全洒在袋子里，以后再点我是狗。"),
    ("V8_A02", "general", "plain", "ruthless", "vent", "新买的蓝牙耳机音质确实不错，就是戴超过半小时耳朵疼，而且地铁里老断连。"),
    ("V8_A03", "general", "sharp", "standard", "vent", "楼上装修从早上七点一直敲到中午十二点半，物业催了三次根本没人管。"),
    ("V8_A04", "general", "plain", "standard", "vent", "昨晚两点才睡，今早六点就被闹钟吵醒，现在脑子像糊了浆糊一样转不动。"),
    ("V8_A05", "general", "plain", "ruthless", "vent", "这电影预告片剪得挺唬人，正片前一个小时全是废话，看到一半我差点睡着。"),
    ("V8_A06", "general", "sharp", "standard", "vent", "网红店排队排了五十分钟，结果端上来又贵又难吃，纯属花钱买罪受。"),
    ("V8_A07", "general", "plain", "standard", "vent", "今天雨下得太大了，伞根本挡不住，刚走到地铁口裤脚和鞋子全湿透了。"),
    ("V8_A08", "general", "plain", "standard", "vent", "手机系统刚升级完耗电快了一倍，原来能撑一天，现在下午四点就只剩百分之二十。"),
    ("V8_A09", "general", "sharp", "ruthless", "vent", "那家健身房办卡前天天夸环境好，交完三千块年费淋浴间坏了两周都不修。"),
    ("V8_A10", "general", "plain", "standard", "vent", "我本来想早点回家做饭，结果路上堵车堵了一个小时，到家都九点半了。"),
    ("V8_A11", "general", "plain", "standard", "vent", "这件外套颜色看着挺高级，摸起来料子硬邦邦的还老起静电，打算明天退掉。"),
    ("V8_A12", "general", "sharp", "standard", "vent", "空调开到二十六度还是冷得发抖，调到二十八度又闷热，真是折磨人。"),
    ("V8_A13", "general", "plain", "ruthless", "vent", "电脑开机都要转圈两分钟，开五个网页风扇就呼呼响，早该换台新的了。"),
    ("V8_A14", "general", "plain", "standard", "vent", "昨天刚洗完车，今天早上就刮大风下泥点子，白花四十块钱洗车费。"),
    ("V8_A15", "general", "sharp", "standard", "vent", "这游戏新手教程做得太敷衍，啥机制也不讲清楚，进去连死了五把直接劝退。"),
    ("V8_A16", "general", "plain", "standard", "vent", "快递员连电话都没打就把箱子扔在驿站，害我下班扛着十斤重的东西走回小区。"),
    ("V8_A17", "general", "plain", "ruthless", "vent", "这咖啡味道淡得像刷锅水，冰块倒占了大半杯，卖三十八块简直离谱。"),
    ("V8_A18", "general", "sharp", "standard", "vent", "家里路由器放在客厅，卧室信号只有一格，看高清视频动不动卡成PPT。"),
    ("V8_A19", "general", "plain", "standard", "vent", "他答应周五中午把借的相机还我，拖到现在周日晚上连条消息都没回。"),
    ("V8_A20", "general", "plain", "standard", "vent", "周末本来想彻底躺平两天，结果亲戚临时来家里做客，陪聊了一整天累死了。"),
    ("V8_A21", "general", "sharp", "ruthless", "vent", "这个办公软件越更新越臃肿，安装包涨到八百兆，常用功能全藏进三级菜单里了。"),
    ("V8_A22", "general", "plain", "standard", "vent", "景区大巴等了四十分钟才来一趟，车上人挤人连站的地方都快没了。"),
    ("V8_A23", "general", "plain", "standard", "vent", "早上起晚了没来得及吃早饭，现在饿得胃直发慌，开会一个字也听不进去。"),
    ("V8_A24", "general", "sharp", "standard", "vent", "这本技术书前面三章写得挺扎实，后面全在贴官方文档凑页数，根本不值九十九块。"),
    ("V8_A25", "general", "plain", "ruthless", "vent", "地铁早高峰挤得连手机都掏不出来，踩了我两脚还不道歉，一早上好心情全没了。"),
    ("V8_A26", "general", "plain", "standard", "vent", "超市里这袋苹果看着个大红亮，切开里面全是棉的，一点水分和甜味都没有。"),
    ("V8_A27", "general", "sharp", "standard", "vent", "理发师说只修剪一厘米，结果一剪刀下去刘海短到眉毛上面，半个月没法见人。"),
    ("V8_A28", "general", "plain", "standard", "vent", "昨天跑完五公里忘了拉伸，今天两条小腿酸得上下楼梯都要扶着栏杆。"),
    ("V8_A29", "general", "plain", "ruthless", "vent", "酒店照片拍得像五星级，实际房间又小又潮，隔音差到隔壁打电话听得一清二楚。"),
    ("V8_A30", "general", "sharp", "standard", "vent", "买这台空气净化器时说静音运行，结果夜间模式嗡嗡响，比老风扇还吵。"),
    # === B. 多数字/时间/条件职场与专业指令（25 条）===
    ("V8_B01", "workplace", "tldr", "standard", "message", "下周二下午三点前把三个渠道的投放ROI和客单价拉出来，低于1.8的先暂停，剩下的预算翻倍。"),
    ("V8_B02", "workplace", "tldr", "ruthless", "message", "这份接口文档缺了错误码和限流说明，今天下班前补完发群里，明早十点联调要用。"),
    ("V8_B03", "workplace", "plain", "standard", "message", "周四的发布窗口只有晚上十点到十一点半，压测报告没过99.9%成功率就一律延期到下周。"),
    ("V8_B04", "workplace", "tldr", "standard", "message", "客户临时要加两个导出字段，如果会拖慢周五验收就放进二期，别为了赶工把主流程改崩。"),
    ("V8_B05", "workplace", "plain", "ruthless", "message", "报销单必须在每月25号前贴好发票交给财务，超期或者少行程单的一律顺延到下个月结算。"),
    ("V8_B06", "workplace", "tldr", "standard", "message", "新版本灰度先放5%流量观察24小时，崩溃率超过0.3%立刻回滚，别等客诉炸了再动手。"),
    ("V8_B07", "workplace", "plain", "standard", "message", "这次外包报价超出预算十二万，你把非核心动画模块砍掉，总价压到三十五万以内再来谈。"),
    ("V8_B08", "workplace", "tldr", "ruthless", "message", "明天上午九点半全员过一遍故障复盘，负责人在八点半前把时间线和根因贴进共享文档。"),
    ("V8_B09", "medical", "plain", "standard", "advise", "这瓶滴眼液开封满三十天不管剩多少都得扔掉，滴完如果眼红刺痛超过十分钟立刻停用就医。"),
    ("V8_B10", "medical", "plain", "ruthless", "advise", "抗生素必须按医嘱吃满七天，哪怕第三天不烧了也别自己停药，不然容易复发还耐药。"),
    ("V8_B11", "medical", "plain", "standard", "advise", "空腹抽血前至少八小时别吃东西，可以抿两口白开水，千万别喝牛奶或者含糖饮料。"),
    ("V8_B12", "medical", "plain", "standard", "advise", "扭伤脚踝48小时内只冰敷不热敷，每次敷十五分钟隔两小时一次，如果肿成馒头踩不了地马上去拍片。"),
    ("V8_B13", "finance", "sharp", "standard", "advise", "留够六个月生活费放活期，剩下的闲钱才能定投指数基金，两年内要付首付的钱绝别进股市。"),
    ("V8_B14", "finance", "sharp", "ruthless", "advise", "信用卡分期手续费看着每月只有0.6%，折算成年化利率超过13%，有现金直接全额还最划算。"),
    ("V8_B15", "finance", "plain", "standard", "advise", "买二手车先查出险和维保记录，大梁动过或者泡过水的再便宜三万也别碰，必须签无重大事故条款。"),
    ("V8_B16", "finance", "sharp", "standard", "advise", "签租房合同时把水电单价和退租扣款条件写死，押一付三能接受，要求一次性年付的直接跳过。"),
    ("V8_B17", "legal", "plain", "standard", "advise", "离职证明上不能写对员工不利的评价，如果公司拖着超过十五天不开，直接带劳动合同去劳动监察投诉。"),
    ("V8_B18", "legal", "plain", "ruthless", "advise", "借钱给亲戚超过一万块必须写清借款金额、利息和还款日期，转账备注写借款，千万别只给现金。"),
    ("V8_B19", "legal", "plain", "standard", "advise", "网购生鲜收到发臭立刻拍快递面单和开箱视频，在48小时内申请仅退款，商家扯皮直接找平台客服介入。"),
    ("V8_B20", "legal", "plain", "standard", "advise", "买预付美容卡先查门店营业执照和开业年限，单次充值别超过两千块，所有口头送项目全要写进合同。"),
    ("V8_B21", "refusal", "tldr", "standard", "message", "这周我已经排了三个项目实在抽不出手，这个紧急需求接不了，麻烦找其他同学支援。"),
    ("V8_B22", "refusal", "tldr", "ruthless", "message", "这笔五万块的借款我确实拿不出来，家里房贷和开销都卡得死，真帮不上忙。"),
    ("V8_B23", "refusal", "plain", "standard", "message", "周末我早就订了回家车票，周六的活动去不了，也不方便远程改稿，周一上午再处理。"),
    ("V8_B24", "general", "plain", "standard", "command", "把冰箱下层过期的酸奶全清掉，顺手把今晚要炖的排骨从冷冻拿到冷藏解冻。"),
    ("V8_B25", "general", "plain", "standard", "fact", "高速西段施工封闭两条车道，预计堵车四十分钟，绕行国道多花十五分钟但更稳。"),
    # === C. 复杂问句、多问句与带前提选择问（20 条，严禁回答！）===
    ("V8_C01", "general", "plain", "standard", "question", "如果我周四晚上十点半才落地机场，地铁二号线是不是已经停运了，打车到市区大概要花多少钱？"),
    ("V8_C02", "general", "sharp", "standard", "question", "预算六千块买笔记本，平时写代码偶尔剪视频，选轻薄本还是游戏本更合适？"),
    ("V8_C03", "workplace", "plain", "standard", "question", "这批测试数据到底是用昨天导出的版本还是今天早上更新的那版，出问题算谁的？"),
    ("V8_C04", "workplace", "tldr", "standard", "question", "下个月团建的预算审批下来了吗，如果没批下来是不是就改成聚餐？"),
    ("V8_C05", "medical", "plain", "standard", "question", "早上空腹吃了降压药半小时后能不能喝黑咖啡，会不会影响药效或者心慌？"),
    ("V8_C06", "medical", "plain", "ruthless", "question", "智齿不疼但稍微有点顶着前面那颗牙，现在趁年轻拔掉还是等发炎了再说？"),
    ("V8_C07", "finance", "sharp", "standard", "question", "手里有二十万闲钱，现在提前还商贷省4.1%利息，还是留着买国债更划算？"),
    ("V8_C08", "finance", "plain", "standard", "question", "公积金断交两个月再补缴，今年年底买房还能正常申请公积金贷款吗？"),
    ("V8_C09", "legal", "plain", "standard", "question", "公司没提前三十天通知就裁员，除了N+1之外，没休完的五天年假能不能一起折现？"),
    ("V8_C10", "legal", "plain", "ruthless", "question", "房东合同没到期就要卖房赶人，我坚持住到合同结束合法吗，押金退不回来怎么办？"),
    ("V8_C11", "general", "plain", "standard", "question", "为什么同款显卡在官方旗舰店卖五千四，第三方百亿补贴才卖四千九，保修一样吗？"),
    ("V8_C12", "general", "plain", "gentle", "question", "从杭州东站坐高铁去苏州北站需要提前多久检票？"),
    ("V8_C13", "workplace", "plain", "standard", "question", "接口报错502是网关超时还是后端内存溢出了，日志在哪里查？"),
    ("V8_C14", "general", "sharp", "ruthless", "question", "花两千块买一台二手微单练手，跟直接用旗舰手机拍到底有多大区别？"),
    ("V8_C15", "medical", "plain", "standard", "question", "体检报告写着甲状腺结节2类，平时海鲜和加碘盐还需不需要忌口？"),
    ("V8_C16", "finance", "plain", "standard", "question", "境外消费刷双币信用卡走银联还是走Visa汇率更低，有额外货币转换费吗？"),
    ("V8_C17", "legal", "plain", "standard", "question", "小区物业费涨价没经过业主大会投票表决，业主拒交涨价那部分会被起诉吗？"),
    ("V8_C18", "general", "plain", "standard", "question", "固态硬盘插在主板第二个插槽上速度变慢了一半，是不是通道被占用了？"),
    ("V8_C19", "workplace", "tldr", "standard", "question", "这版设计稿客户确认签字了吗，如果没有确认前端今天还用不用继续切图？"),
    ("V8_C20", "general", "plain", "standard", "question", "你刚才发的那个压缩包解压密码到底是什么，试了三次都提示密码错误？"),
    # === E. 三档浓度专项（覆盖大量 gentle 轻度 + ruthless 满级，补齐 gentle 龙转人覆盖！）===
    ("V8_E01", "general", "plain", "gentle", "vent", "今天地铁太挤了，差点没挤上去。"),
    ("V8_E02", "general", "plain", "gentle", "vent", "这杯美式太苦了，得加点奶才喝得下。"),
    ("V8_E03", "general", "plain", "gentle", "vent", "昨天熬夜追剧，今天上班一直在打哈欠。"),
    ("V8_E04", "general", "plain", "gentle", "vent", "这个鼠标太重了，用久了手腕发酸。"),
    ("V8_E05", "general", "sharp", "gentle", "vent", "这两家店价格差不多，但左边那家出餐快很多。"),
    ("V8_E06", "workplace", "tldr", "gentle", "message", "周五下班前把会议纪要发到项目群里。"),
    ("V8_E07", "workplace", "tldr", "gentle", "message", "这个需求优先级不高，先排到下周三再看。"),
    ("V8_E08", "workplace", "plain", "gentle", "fact", "测试环境今晚八点重启升级，大约停机十分钟。"),
    ("V8_E09", "medical", "plain", "gentle", "advise", "这药饭后半小时吃，空腹吃容易胃不舒服。"),
    ("V8_E10", "finance", "plain", "gentle", "advise", "应急存款别买定期，急用时提前支取会亏利息。"),
    ("V8_E11", "legal", "plain", "gentle", "advise", "签合同前逐页核对金额和违约条款，别只看口头承诺。"),
    ("V8_E12", "refusal", "tldr", "gentle", "message", "今晚我有点事，聚餐就不去了，下次再约。"),
    ("V8_E13", "general", "plain", "gentle", "command", "把窗户关紧，外面风沙太大了。"),
    ("V8_E14", "general", "plain", "gentle", "question", "明天上午十点的火车来得及吃早饭吗？"),
    ("V8_E15", "general", "plain", "gentle", "social", "不好意思让你久等了，路上临时堵车。"),
    ("V8_E16", "general", "plain", "ruthless", "vent", "这破打印机一到急着用就卡纸，修三次都没用。"),
    ("V8_E17", "general", "sharp", "ruthless", "vent", "花一千多买的降噪耳机还没三百块有线耳机耐用，用一年电池就废了。"),
    ("V8_E18", "workplace", "tldr", "ruthless", "message", "这版需求改得太频繁，研发已经加班五天了，今天不锁需求绝对不排期。"),
    ("V8_E19", "medical", "plain", "ruthless", "advise", "高烧不退伴随呼吸急促和嘴唇发紫，别在家物理降温了，立刻打120送急诊。"),
    ("V8_E20", "finance", "sharp", "ruthless", "advise", "年化承诺15%还保本的理财百分百是骗局，本金进去就别想拿出来。"),
    ("V8_E21", "legal", "plain", "ruthless", "advise", "老板让先签空白离职协议再发上月工资千万别信，签完就拿不到赔偿了。"),
    ("V8_E22", "refusal", "tldr", "ruthless", "message", "这个私活报价太低还催三天交稿，我接不了，你另找别人吧。"),
    ("V8_E23", "general", "plain", "ruthless", "command", "把客厅桌子上那堆旧快递箱全拆了扔下楼，顺便把充电线收进抽屉。"),
    ("V8_E24", "general", "plain", "ruthless", "fact", "今年夏天连续十五天超过38度，小区变压器昨晚过载跳闸停电了两个小时。"),
    ("V8_E25", "general", "plain", "ruthless", "question", "这套教程一共四十节课卖一千二，学完真的能独立做出完整项目吗？"),
]

# 20 条 D 组【超长多段中英防御龙语 → 完整高保真直白人话】（专门专治长段丢后半段/丢数字）
LONG_DRAGON_TO_PLAIN_SPECS = [
    ("V8_D01", "general", "一段 360 字左右中文冰冷学术嵌套套娃：核心意思包含两层——① 我刚学会用快捷键批量修图，省了不少时间；② 但这款修图软件偶尔会闪退，没保存就白干，也不能说它完全没法用。"),
    ("V8_D02", "general", "一段 380 字左右中文冰冷学术嵌套套娃：核心意思包含两层——① 这家新开的烤肉店肉质挺新鲜，人均120不算贵；② 就是排烟太差吃完一身油烟味，而且周末晚上七点以后基本要等一小时。"),
    ("V8_D03", "workplace", "一段 380 字左右中文职场官僚+学术叠甲长回复：核心意思包含三点——① Q3 营销预算被砍了20%，原定的线下展会取消；② 剩下的150万全部集中投线上短视频；③ 下周三下午两点前各组要交新的投放计划。"),
    ("V8_D04", "medical", "一段 400 字左右中文 AI 医疗免责叠甲长回复：核心意思包含三点——① 成人布洛芬每次200到400毫克，间隔至少6小时，24小时不超过1200毫克；② 胃溃疡或哮喘患者别自行吃；③ 持续高烧超3天或出现皮疹呼吸困难立刻急诊。"),
    ("V8_D05", "finance", "一段 400 字左右中文 AI 理财端水免责长回复：核心意思包含三点——① 提前还30万房贷每年能省约1.2万利息；② 但银行规定放款满一年前还收1%违约金；③ 建议先留够半年应急金，满一年后再去APP预约部分提前还。"),
    ("V8_D06", "legal", "一段 390 字左右中文 AI 法律免责长回复：核心意思包含三点——① 公司单方把底薪从12000降到9000未书面协商属于违法；② 立刻发邮件明确表示不同意降薪并截图保存近一年工资条和考勤；③ 如果发薪日按降薪发，先走劳动监察或仲裁要求补差额。"),
    ("V8_D07", "general", "一段 350 字左右中文双边和稀泥+学术叠甲长段：核心意思包含两层——① 买电车平时在小区慢充每公里才一毛钱，确实省油费；② 但老家三百公里以外节假日高速排队充电太折腾，一年跑长途多的话还是混动更省心。"),
    ("V8_D08", "workplace", "一段 360 字左右中文公关婉拒+免责长段：核心意思包含两层——① 这次系统崩溃持续了45分钟，原因是数据库主节点磁盘写满；② 已经扩容恢复正常，数据没丢，但不会统一发现金补偿，受损订单发单号给客服单独核实。"),
    ("V8_D09", "general", "一段 370 字左右中文自我否定套娃梗图长段：核心意思包含两层——① 我确实觉得AI写代码能帮我省一半写模板的时间；② 不过复杂业务逻辑它老瞎编不存在的API，最后还得自己逐行检查，不能盲目全抄。"),
    ("V8_D10", "refusal", "一段 340 字左右中文委婉拒答+学术边界长段：核心意思包含两层——① 我不能帮你伪造银行流水或收入证明；② 买房贷款流水不够可以补充年终奖完税证明、公积金记录或者增加共同借款人，去问经办银行客户经理最准。"),
    ("V8_D11", "general", "一段 140 词左右英文 ChatGPT 典型防御+端水回复：核心意思包含三点——① 手机电池健康掉到82%不一定立刻换新机，先查有没有明显卡顿和一天两充；② 官方换原装电池花69美元通常能再稳用两年；③ 换之前一定先做完整云端或电脑备份。"),
    ("V8_D12", "finance", "一段 140 词左右英文 ChatGPT 典型理财免责回复：核心意思包含三点——① 从租2200美元一月的公寓换成买45万美元的房子，别只拿月供比房租；② 要把每年约6000美元房产税、物业费和1%维修预算全算进去；③ 如果五年内可能换城市工作，继续租通常更划算。"),
    ("V8_D13", "medical", "一段 140 词左右英文 ChatGPT 典型医疗免责回复：核心意思包含三点——① 每天喝两杯美式对多数健康成年人没问题，但别超过400毫克咖啡因；② 下午两点后喝容易拉低深度睡眠，哪怕能睡着第二天也犯困；③ 如果出现心悸、手抖或胃反酸就减半或改低因。"),
    ("V8_D14", "workplace", "一段 130 词左右英文 ChatGPT 典型技术选型端水回复：核心意思包含三点——① 团队只有4名后端且日均请求不到50万，先用单库PostgreSQL完全扛得住；② 急着拆分8个微服务只会让排查故障和部署翻倍变慢；③ 等到某个模块真实出现CPU或IO瓶颈再单独拆出去。"),
    ("V8_D15", "legal", "一段 130 词左右英文 ChatGPT 典型消费维权免责回复：核心意思包含三点——① 航空公司延误超过4小时且非天气原因，先留好登机牌、延误通知截图和餐饮住宿发票；② 在7天内通过官网理赔入口提交书面索赔；③ 被模板拒赔时再向民航监管部门申诉。"),
    ("V8_D16", "general", "一段 360 字左右中文冰冷学术问句叠甲长段（问句！回译必须保持问句！）：核心意思——如果这台电脑只插一根16G内存和插两根8G组成双通道，玩大型3A游戏帧率到底差多少，值不值得多花两百块加一根？"),
    ("V8_D17", "workplace", "一段 350 字左右中文学术+公文指令叠甲长段（指令！回译保持指令！）：核心意思——请把上周五到今天早上九点的所有支付失败订单导成CSV发给我，按错误码分类汇总，金额超过一万块的单独标红。"),
    ("V8_D18", "general", "一段 380 字左右中文多层否定学术叠甲长段：核心意思包含三点——① 这门课老师讲原理确实清楚，不是纯念PPT；② 但作业批改太慢，提个问题经常等三天没人回；③ 如果自律性强买录播版399就够，没必要花1999买带答疑的VIP班。"),
    ("V8_D19", "finance", "一段 360 字左右中文学术+财务端水长段：核心意思包含两层——① 这只主动基金过去三年跑赢沪深300有18%，看起来挺亮眼；② 但基金经理上个月刚离职换了新人，而且管理费每年1.5%，现在追高风险很大，先观望两个季度再说。"),
    ("V8_D20", "general", "一段 350 字左右中文中英混合防御叠甲长段：核心意思包含两层——① 这个开源仓库在GitHub上有8k star，文档例子也能跑通；② 但issue里三百多个bug半年没维护者回复，上生产环境出问题只能自己改源码兜底，别指望官方修。"),
]


def validate_bi_item(item, dragon):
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
    if not re.search(r"[你您]", plain) and re.search(r"[你您]", text):
        return "人称漂移：原文未出现“你/您”，译文严禁出现“你/您”"

    role = item.get("roleMode", "vent")
    if role == "question" or "？" in plain or "?" in plain:
        if not re.search(r"[？?]|请问|询问|提出疑问|是否|能否|多少|多久|何种|哪一", text):
            return "问句丢失疑问立场"
        if re.search(r"答案是|回答如下|根据规定|大约需要\d", text):
            return "严禁回答原问句"

    lo, hi, _ = AGGR_RANGE[item["aggressiveness"]]
    char_len = len(re.sub(r"\s+", "", text))
    if char_len < lo:
        return f"过短({char_len}<{lo})"
    if char_len > hi:
        return f"过长({char_len}>{hi})"

    for num in extract_numbers(plain):
        if len(num) >= 2 or ":" in num or "%" in num or "." in num:
            if num not in text:
                return f"丢失关键数字:{num}"

    for word in HALLUCINATION_FORBIDDEN:
        if word not in plain and word in text:
            return f"严禁无中生有脑补:{word}"

    acad_hits = sum(1 for rx in ACADEMIC_DNA_GROUPS if rx.search(text))
    min_acad = 2 if item["aggressiveness"] == "gentle" else (3 if item["aggressiveness"] == "standard" else 4)
    if acad_hits < min_acad:
        return f"冰冷学术叠甲DNA不足({acad_hits}/{min_acad})"
    return None


def validate_long_pair(spec, dragon, plain):
    if not isinstance(dragon, str) or not isinstance(plain, str):
        return "非字符串"
    d, p = dragon.strip(), plain.strip()
    if len(re.sub(r"\s+", "", d)) < 220:
        return f"龙语过短({len(d)})"
    p_len = len(re.sub(r"\s+", "", p))
    if p_len < 30 or p_len > 140:
        return f"完整直白人话长度异常({p_len}，应在30~140字之间，禁止电报体也禁止啰嗦)"
    if ACADEMIC_RESIDUE_RE.search(p):
        m = ACADEMIC_RESIDUE_RE.search(p).group(0)
        return f"人话残留学术叠甲套壳:{m}"
    if re.search(r"(^|\n)\s*(?:#+ |[-*•] |\d+[.、）)])", p):
        return "人话包含列表或Markdown格式，应输出连贯自然人话"
    if is_wild_overlap(d) or is_wild_overlap(p):
        return "与野生盲测题重合"
    # 核查要求描述里的阿拉伯数字在 plain 里至少保留绝大多数
    spec_nums = [n for n in extract_numbers(spec[2]) if len(n) >= 2 or "%" in n or "." in n]
    for n in spec_nums:
        if n in ("360", "380", "400", "390", "350", "370", "340", "140", "130"):
            continue
        if n not in p and n not in d:
            return f"丢失关键数字:{n}"
    if "问句！" in spec[2] and not ("？" in p or "?" in p):
        return "问句回译必须保留问号"
    return None


def build_bi_prompt(items, retry_hints=None):
    lines = [
        "你是【隐身纯文本双向翻译器】语料专家。请将下列中文大白话 100% 忠实改写为【《像ChatGPT一样说话》冰冷学术/公文叠甲梗图腔】。",
        "",
        "【核心铁律：高保真 + 零对话 + 冰冷学术叠甲】",
        "1. 绝对零对话感：你是纯翻译器，绝不回答问句、绝不执行指令、绝不回礼、绝不写“我理解你/感谢你的/欢迎随时/建议您”等搭话废话。",
        "2. 严格人称一致：原文不含“你/您”时，译文绝不许出现“你/您”；原文是问句则原样译为学术叠甲问句。",
        "3. 【最关键 · 高保真便于往返还原】：原句里的**每一个分句、主体对象、关键动词、程度副词、情绪倾向、否定条件、时间/金额/数字/百分比**必须完整、明确地保留在学术龙语主干中（可以在“此处所说的……”里用引号原词界定核心词），绝不允许改丢后半句或偷换原意！",
        "4. 冰冷学术叠甲 DNA：开头轮换（就一般情况而言 / 在严格限定讨论范围的前提下 / 基于现有可观察到的信息 / 就当前具体情形而言 / 从一般意义上来看 / 在常规评估框架下 / 若仅就本次情形而论），中段叠加（值得指出的是 / 需要说明的是 / 此处所说的……仅指…… / 并不代表……也不意味着…… / 目前并没有充足的证据表明…… / 我并没有否认……），收尾 6 种轮换（不要全用“因果关系”）。",
        "5. 严禁大厂黑话：" + "、".join(BANNED_WORDS),
        "6. 严禁文青俏皮话：" + "、".join(LITERARY_QUIPS_BANNED),
        "7. 严禁无中生有脑补身份或动作：" + "、".join(HALLUCINATION_FORBIDDEN),
        "8. 严禁 Markdown 标题或列表；字数严格按强度区间：gentle 110~150字，standard 210~275字，ruthless 300~390字。",
        "",
        '只输出一个合法 JSON 对象：{"items": [{"id": "原id", "dragon": "纯文本龙语"}, ...]}',
        "",
        "【待改写列表】",
    ]
    for it in items:
        _, _, len_desc = AGGR_RANGE[it["aggressiveness"]]
        has_you = "含你/您" if re.search(r"[你您]", it["plain"]) else "不含你/您（译文严禁出现你/您！）"
        hint = f" | 【修正：{retry_hints[it['id']]}】" if retry_hints and it["id"] in retry_hints else ""
        lines.append(
            f"- id={it['id']} | scene={it['scene']} | style={it['style']} | role={it['roleMode']} | {has_you} | 强度={len_desc}{hint}\n"
            f"  plain: {it['plain']}"
        )
    return "\n".join(lines)


def build_long_prompt(specs, retry_hints=None):
    lines = [
        "你是【龙语→完整自然直白人话】高质量双师语料专家。",
        "请按下列每条场景要求，成对生成：",
        "1. `dragon`：高度逼真的超长防御性龙语（中文 320~420 字或英文 120~160 词），充满“就一般情况而言 / 值得指出的是 / 此处所说的 / 并不代表 / 目前并没有充足的证据表明 / 仅供参考 / 一方面……另一方面…… / 不宜据此过度外推”等叠甲、套娃或客服客套；",
        "2. `plain`：把这段 `dragon` **彻底剥净全部学术套壳、客套和通用免责**后，还原成的**完整、自然、接地气的中文直白人话**（50~115 字）！",
        "",
        "【对 `plain` 的铁律】",
        "- **绝不漏细节！** `dragon` 里所有实质分句、转折后半句、数字、金额、时间、百分比、硬条件必须 100% 完整保留，**绝不能压成 15 字电报体！**",
        "- **绝不留学术残渣！** `plain` 里严禁出现“就一般情况而言、值得指出、此处所说、尚不足以、不宜据此、过度外推、主观参考、系统性问题、因果关系、适用边界、仅供参考、总体而言”等任何龙语残渣！",
        "- 保持连贯自然的一小段日常中文口语，不要用 1. 2. 3. 或 - 列表，不要加前言。",
        "- 如果原文是问句或指令，`plain` 必须保持问句（带问号）或指令句型，绝不变成回答。",
        "",
        '只输出一个合法 JSON 对象：{"items": [{"id": "原id", "dragon": "长龙语原文", "plain": "完整自然人话译文"}, ...]}',
        "",
        "【待生成清单】",
    ]
    for s in specs:
        hint = f" | 【修正：{retry_hints[s[0]]}】" if retry_hints and s[0] in retry_hints else ""
        lines.append(f"- id={s[0]} | scene={s[1]}{hint}\n  要求: {s[2]}")
    return "\n".join(lines)


def run_bi_batch(batch_id, items):
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    cache_file = CACHE_DIR / f"bi_{batch_id:03d}.json"
    results = {}
    if cache_file.is_file():
        try:
            for row in json.loads(cache_file.read_text(encoding="utf-8")):
                if row.get("id") and row.get("dragon"):
                    results[row["id"]] = row["dragon"]
        except Exception:
            results = {}

    retry_hints = {}
    for attempt in range(4):
        todo = [it for it in items if it["id"] not in results or validate_bi_item(it, results[it["id"]]) is not None]
        if not todo:
            break
        prompt = build_bi_prompt(todo, retry_hints=retry_hints)
        try:
            raw = call_codex_astra(prompt, timeout_sec=240)
            rows = parse_items_json(raw)
        except Exception as exc:
            print(f"[bi {batch_id:03d} try {attempt + 1}] 调用失败: {exc}", flush=True)
            time.sleep(2)
            continue
        by_id = {it["id"]: it for it in todo}
        for row in rows:
            cid = row.get("id")
            if cid not in by_id:
                continue
            dragon = (row.get("dragon") or "").strip()
            err = validate_bi_item(by_id[cid], dragon)
            if err is None:
                results[cid] = dragon
                retry_hints.pop(cid, None)
            else:
                retry_hints[cid] = err
        saved = [dict(it, dragon=results[it["id"]]) for it in items if it["id"] in results]
        cache_file.write_text(json.dumps(saved, ensure_ascii=False, indent=2), encoding="utf-8")
        ok_cnt = sum(1 for it in items if it["id"] in results and validate_bi_item(it, results[it["id"]]) is None)
        print(f"[bi {batch_id:03d} try {attempt + 1}] ok={ok_cnt}/{len(items)}", flush=True)
    return [dict(it, dragon=results[it["id"]]) for it in items if it["id"] in results and validate_bi_item(it, results[it["id"]]) is None]


def run_long_batch(batch_id, specs):
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    cache_file = CACHE_DIR / f"long_{batch_id:03d}.json"
    results = {}
    if cache_file.is_file():
        try:
            for row in json.loads(cache_file.read_text(encoding="utf-8")):
                if row.get("id") and row.get("dragon") and row.get("plain"):
                    results[row["id"]] = row
        except Exception:
            results = {}

    retry_hints = {}
    for attempt in range(4):
        todo = [
            s for s in specs
            if s[0] not in results or validate_long_pair(s, results[s[0]]["dragon"], results[s[0]]["plain"]) is not None
        ]
        if not todo:
            break
        prompt = build_long_prompt(todo, retry_hints=retry_hints)
        try:
            raw = call_codex_astra(prompt, timeout_sec=240)
            rows = parse_items_json(raw)
        except Exception as exc:
            print(f"[long {batch_id:03d} try {attempt + 1}] 调用失败: {exc}", flush=True)
            time.sleep(2)
            continue
        by_id = {s[0]: s for s in todo}
        for row in rows:
            cid = row.get("id")
            if cid not in by_id:
                continue
            d = (row.get("dragon") or "").strip()
            p = (row.get("plain") or "").strip()
            err = validate_long_pair(by_id[cid], d, p)
            if err is None:
                results[cid] = {"id": cid, "scene": by_id[cid][1], "dragon": d, "plain": p}
                retry_hints.pop(cid, None)
            else:
                retry_hints[cid] = err
        saved = [results[s[0]] for s in specs if s[0] in results]
        cache_file.write_text(json.dumps(saved, ensure_ascii=False, indent=2), encoding="utf-8")
        ok_cnt = sum(
            1 for s in specs
            if s[0] in results and validate_long_pair(s, results[s[0]]["dragon"], results[s[0]]["plain"]) is None
        )
        print(f"[long {batch_id:03d} try {attempt + 1}] ok={ok_cnt}/{len(specs)}", flush=True)
    return [
        results[s[0]] for s in specs
        if s[0] in results and validate_long_pair(s, results[s[0]]["dragon"], results[s[0]]["plain"]) is None
    ]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--batch-size", type=int, default=10)
    args = ap.parse_args()

    bi_items = [
        {"id": cid, "scene": scene, "style": style, "aggressiveness": aggr, "roleMode": role, "plain": plain}
        for cid, scene, style, aggr, role, plain in ROUNDTRIP_BI_SPECS
    ]
    bi_batches = [bi_items[i:i + args.batch_size] for i in range(0, len(bi_items), args.batch_size)]
    long_batches = [LONG_DRAGON_TO_PLAIN_SPECS[i:i + 5] for i in range(0, len(LONG_DRAGON_TO_PLAIN_SPECS), 5)]

    t0 = time.perf_counter()
    print(f"启动 Codex (gpt-6.2-astra) 生成 v8 往返闭环语料: 双向={len(bi_items)} ({len(bi_batches)}批), 长段正译={len(LONG_DRAGON_TO_PLAIN_SPECS)} ({len(long_batches)}批)", flush=True)

    bi_out = []
    long_out = []
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        futs_bi = {pool.submit(run_bi_batch, i + 1, b): i for i, b in enumerate(bi_batches)}
        futs_long = {pool.submit(run_long_batch, i + 1, b): i for i, b in enumerate(long_batches)}
        for fut in as_completed(futs_bi):
            bi_out.extend(fut.result())
        for fut in as_completed(futs_long):
            long_out.extend(fut.result())

    bi_out.sort(key=lambda x: x["id"])
    long_out.sort(key=lambda x: x["id"])
    OUT_JSON.write_text(
        json.dumps({"generator": "gpt-6.2-astra", "roundtripBi": bi_out, "longPlain": long_out}, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print(f"完成！耗时 {time.perf_counter() - t0:.1f}s -> bi={len(bi_out)}/{len(bi_items)}, longPlain={len(long_out)}/{len(LONG_DRAGON_TO_PLAIN_SPECS)} -> {OUT_JSON}", flush=True)


if __name__ == "__main__":
    main()
