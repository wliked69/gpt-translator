"""构建 v6 极致封神版 GPT-6 龙语数据集。

相对 v5 的核心升级：
1. 纳入 240 条 v6 Astra 极致强化语料（groupE_v6：高浓度概念界定/假否定套娃、医疗零脑补专项、吐槽/发信边界区隔）；
2. 将绝品 groupC_nested（100 条封神套娃）中偏紧凑条目同步注入默认 standard 档，让默认档直接吃满真 GPT-6 灵魂；
3. 对 groupB_v5 / groupD_v5 执行严苛质量清洗：剔除 <145 字的偏短真人感 standard 样本，并用 v6 脑补规则全库清扫；
4. 全量保护所有野生盲测题与 verify_9b_gguf.py 全部 20+ 实战考题，确保 0 泄露公平评测；
5. 扩大 imatrix 校准语料覆盖面以支持 128 块高精度校准量化。
"""

from collections import Counter, defaultdict
import json
from pathlib import Path
import random
import re
import sys

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT))

from longyu.engine import analyze_and_translate, count_characters
from longyu.local_model import build_local_model_messages
from finetune.generate_v6_astra import BANNED_WORDS, HALLUCINATION_FORBIDDEN

SEED = 202613
OUT_DIR = HERE / "dataset_v6"

# 严格保护全部野生盲测题 + verify_9b_gguf.py 全量 20 题，绝不进入 train/val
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
    # 新增医疗零脑补专项盲测题保护
    "发烧到39.5度或者出现抽搐必须马上送急诊，退烧药别在四小时内重复吃",
    "止痛药一天最多吃三次，胃出血或者拉黑便立刻停药去医院",
    "吃了扑尔敏会犯困，八小时内千万别开车上高速",
    "伤口红肿流脓还发低烧别自己抹药膏了，今天直接去外科清创",
    # 旧有私有实体保护
    "栖镜湾的首付上限是42万元",
    "North Quay archive opens at 10:45",
    "把雁窗的审稿意见在周二17:20前发我",
    "知棠诊所的复诊时间",
)

A_VAL_QUOTA = {
    "tech_subtle": 3, "medical": 2, "finance": 2, "legal": 2,
    "workplace": 2, "refusal": 2, "service": 2, "english": 3,
}
B_VAL_QUOTA = {"workplace": 4, "refusal": 3, "medical": 3, "finance": 3, "legal": 2, "general": 3}
C_VAL_QUOTA = {"nested_hedge": 3, "academic_bloat": 3, "corporate_spin": 3, "roundabout_verdict": 3}
D_VAL_QUOTA = {"general": 5, "workplace": 3, "refusal": 2, "finance": 2, "medical": 2, "legal": 2}
E_VAL_QUOTA = {"general": 8, "medical": 5, "workplace": 5, "refusal": 2, "finance": 2, "legal": 2}


def is_wild_overlap(text):
    norm = "".join(text.split())
    for needle in WILD_PROTECTED_SUBSTRINGS:
        if "".join(needle.split()) in norm:
            return True
    return False


def has_hallucination(plain, dragon):
    for w in HALLUCINATION_FORBIDDEN:
        if w not in plain and w in dragon:
            return w
    return None


def load_sources():
    raw_main = json.loads((HERE / "v2_gpt_dragon.json").read_text(encoding="utf-8"))
    raw_trans_a = json.loads((HERE / "v3_antigravity_ultra_plain.json").read_text(encoding="utf-8"))["translations"]
    raw_c = json.loads((HERE / "v4_gpt_nested_dragon.json").read_text(encoding="utf-8"))["groupC"]
    raw_trans_c = json.loads((HERE / "v4_antigravity_nested_plain.json").read_text(encoding="utf-8"))["translations"]
    raw_v5 = json.loads((HERE / "v5_astra_dragon.json").read_text(encoding="utf-8"))
    raw_v6 = json.loads((HERE / "v6_astra_elite.json").read_text(encoding="utf-8"))

    group_a = [
        {"id": r["id"], "tag": r["tag"], "dragon": r["dragon"].strip(), "plain": raw_trans_a[r["id"]].strip()}
        for r in raw_main["groupA"]
        if not is_wild_overlap(r["dragon"]) and not is_wild_overlap(raw_trans_a[r["id"]])
    ]
    group_c = [
        {
            "id": r["id"],
            "category": r["category"],
            "dragon": r["dragon"].strip(),
            "plain": raw_trans_c[r["id"]].strip(),
            "seedCore": r.get("seedCore", raw_trans_c[r["id"]]).strip(),
        }
        for r in raw_c
        if not is_wild_overlap(r["dragon"]) and not is_wild_overlap(r.get("seedCore", ""))
    ]

    def clean_v5_group(rows):
        kept = []
        dropped_short = 0
        dropped_hallu = 0
        for r in rows:
            plain = r["plain"].strip()
            dragon = r["dragon"].strip()
            if is_wild_overlap(plain) or is_wild_overlap(dragon):
                continue
            if has_hallucination(plain, dragon):
                dropped_hallu += 1
                continue
            aggr = r.get("aggressiveness", "standard")
            dlen = count_characters(dragon)
            # 淘汰偏短的 standard（<145字）与偏短的 ruthless（<200字），根治真人感偏短回退
            if aggr == "standard" and dlen < 145:
                dropped_short += 1
                continue
            if aggr == "ruthless" and dlen < 200:
                dropped_short += 1
                continue
            kept.append({
                "id": r["id"],
                "scene": r["scene"],
                "style": r["style"],
                "aggressiveness": aggr,
                "flavor": r.get("flavor", "nested_hedge"),
                "plain": plain,
                "dragon": dragon,
            })
        return kept, dropped_short, dropped_hallu

    group_b, b_short, b_hallu = clean_v5_group(raw_v5["groupB_v5"])
    group_d, d_short, d_hallu = clean_v5_group(raw_v5["groupD_v5"])
    print(f"Cleaned v5: B kept={len(group_b)} (drop short={b_short}, hallu={b_hallu}); "
          f"D kept={len(group_d)} (drop short={d_short}, hallu={d_hallu})")

    group_e = []
    for r in raw_v6["groupE_v6"]:
        plain = r["plain"].strip()
        dragon = r["dragon"].strip()
        if is_wild_overlap(plain) or is_wild_overlap(dragon):
            continue
        if has_hallucination(plain, dragon):
            continue
        group_e.append({
            "id": r["id"],
            "scene": r["scene"],
            "style": r["style"],
            "aggressiveness": r["aggressiveness"],
            "flavor": r["flavor"],
            "roleMode": r.get("roleMode", "vent"),
            "plain": plain,
            "dragon": dragon,
        })
    return group_a, group_b, group_c, group_d, group_e


def make_to_plain_sample(item_id, source_group, dragon_text, plain_text, *, intensity="standard"):
    draft = analyze_and_translate(dragon_text, style="auto", aggressiveness=intensity, direction="auto")
    auto_ok = draft["direction"] == "to_plain"
    if not auto_ok:
        draft = analyze_and_translate(dragon_text, style="auto", aggressiveness=intensity, direction="to_plain")
    messages = build_local_model_messages(dragon_text, draft, None)
    messages.append({"role": "assistant", "content": plain_text})
    return {
        "id": f"{item_id}_to_plain",
        "sourceId": item_id,
        "sourceGroup": source_group,
        "direction": "to_plain",
        "autoDirectionMatched": auto_ok,
        "scene": draft["detectedScene"],
        "style": draft["style"],
        "aggressiveness": draft["aggressiveness"],
        "inputChars": count_characters(dragon_text),
        "outputChars": count_characters(plain_text),
        "messages": messages,
    }


def make_to_dragon_sample(item, source_group):
    plain_text = item["plain"]
    dragon_text = item["dragon"]
    style = item.get("style", "auto")
    aggr = item.get("aggressiveness", "standard")
    draft = analyze_and_translate(plain_text, style=style, aggressiveness=aggr, direction="to_dragon")
    # 对于明确的日常吐槽（vent）如果 engine 误判成了 workplace，尊重标注的 style，保持与真实调用兼容
    messages = build_local_model_messages(plain_text, draft, None)
    messages.append({"role": "assistant", "content": dragon_text})
    return {
        "id": f"{item['id']}_to_dragon",
        "sourceId": item["id"],
        "sourceGroup": source_group,
        "direction": "to_dragon",
        "autoDirectionMatched": True,
        "scene": draft["detectedScene"],
        "style": draft["style"],
        "aggressiveness": draft["aggressiveness"],
        "inputChars": count_characters(plain_text),
        "outputChars": count_characters(dragon_text),
        "messages": messages,
    }


def sample_val_ids(items, key_field, quotas, rng):
    by_key = defaultdict(list)
    for x in items:
        by_key[x[key_field]].append(x)
    picked_ids = set()
    for k, q in quotas.items():
        pool = list(by_key[k])
        rng.shuffle(pool)
        picked = []
        short = next((x for x in pool if len(x.get("plain", "")) <= 15), None)
        if short:
            picked.append(short)
        for aggr in ("gentle", "ruthless", "standard"):
            cand = next((x for x in pool if x.get("aggressiveness") == aggr and x not in picked), None)
            if cand and len(picked) < q:
                picked.append(cand)
        for x in pool:
            if len(picked) >= q:
                break
            if x not in picked:
                picked.append(x)
        picked_ids.update(x["id"] for x in picked)
    return picked_ids


def validate_samples(train_rows, val_rows):
    train_sids = {r["sourceId"] for r in train_rows}
    val_sids = {r["sourceId"] for r in val_rows}
    if train_sids & val_sids:
        raise RuntimeError(f"sourceId 泄露: {sorted(train_sids & val_sids)[:10]}")
    train_inputs = {r["messages"][1]["content"] for r in train_rows}
    val_inputs = {r["messages"][1]["content"] for r in val_rows}
    if train_inputs & val_inputs:
        raise RuntimeError(f"输入文本泄露: {len(train_inputs & val_inputs)} 条")

    buzz_hits = []
    for split_name, rows in (("train", train_rows), ("val", val_rows)):
        for row in rows:
            msgs = row["messages"]
            if [m["role"] for m in msgs] != ["system", "user", "assistant"]:
                raise RuntimeError(f"{split_name} {row['id']} 角色格式错")
            ans = msgs[2]["content"]
            if not ans.strip() or re.search(r"</?\s*think\s*>", ans, re.I):
                raise RuntimeError(f"{split_name} {row['id']} 译文异常")
            for m in msgs:
                if is_wild_overlap(m["content"]):
                    raise RuntimeError(f"{split_name} {row['id']} 与野生盲测题重合")
            if row["direction"] == "to_dragon" and row["sourceGroup"] in ("groupB_v5", "groupD_v5", "groupE_v6"):
                for w in BANNED_WORDS:
                    if w in ans:
                        buzz_hits.append((row["id"], w))
    if buzz_hits:
        raise RuntimeError(f"反向龙语命中禁词: {buzz_hits[:10]}")


def write_imatrix_calib(train_rows, val_rows, out_path, rng):
    """生成覆盖中英正反多场景的高密度 imatrix 校准语料（供 128 块校准）。"""
    pool = list(val_rows) + rng.sample(train_rows, min(220, len(train_rows)))
    blocks = []
    for row in pool[:260]:
        s, u, a = (m["content"] for m in row["messages"])
        blocks.append(
            f"<|im_start|>system\n{s}<|im_end|>\n"
            f"<|im_start|>user\n{u}<|im_end|>\n"
            f"<|im_start|>assistant\n<think>\n\n</think>\n\n{a}<|im_end|>\n"
        )
    out_path.write_text("\n".join(blocks), encoding="utf-8")


def main():
    rng = random.Random(SEED)
    group_a, group_b, group_c, group_d, group_e = load_sources()
    print(f"Loaded v6 sources: A={len(group_a)}, B_v5={len(group_b)}, C_v4={len(group_c)}, D_v5={len(group_d)}, E_v6={len(group_e)}")

    a_val_ids = sample_val_ids(group_a, "tag", A_VAL_QUOTA, rng)
    b_val_ids = sample_val_ids(group_b, "scene", B_VAL_QUOTA, rng)
    c_val_ids = sample_val_ids(group_c, "category", C_VAL_QUOTA, rng)
    d_val_ids = sample_val_ids(group_d, "scene", D_VAL_QUOTA, rng)
    e_val_ids = sample_val_ids(group_e, "scene", E_VAL_QUOTA, rng)

    val_rows = []
    train_rows = []

    # 1. Group A（中英全场景正向脱水）
    for idx, item in enumerate(group_a):
        if item["id"] in a_val_ids:
            val_rows.append(make_to_plain_sample(item["id"], "groupA", item["dragon"], item["plain"]))
        else:
            aggr = "ruthless" if idx % 4 == 0 else "standard"
            train_rows.append(make_to_plain_sample(item["id"], "groupA", item["dragon"], item["plain"], intensity=aggr))

    # 2. Group C（100 条绝品 GPT-6 嵌套套娃：较紧凑的一半注入 standard，超长一半注入 ruthless，让默认档直接封神！）
    c_lens = sorted(count_characters(x["dragon"]) for x in group_c)
    c_median = c_lens[len(c_lens) // 2] if c_lens else 290
    for idx, item in enumerate(group_c):
        c_aggr = "standard" if count_characters(item["dragon"]) <= c_median else "ruthless"
        c_rev = {
            "id": item["id"],
            "plain": item["seedCore"],
            "dragon": item["dragon"],
            "style": "sharp" if idx % 2 == 0 else "plain",
            "aggressiveness": c_aggr,
        }
        if item["id"] in c_val_ids:
            val_rows.append(make_to_plain_sample(item["id"], "groupC_nested", item["dragon"], item["plain"]))
            val_rows.append(make_to_dragon_sample(c_rev, "groupC_nested"))
        else:
            aggr = "ruthless" if idx % 3 == 0 else "standard"
            train_rows.append(make_to_plain_sample(item["id"], "groupC_nested", item["dragon"], item["plain"], intensity=aggr))
            train_rows.append(make_to_dragon_sample(c_rev, "groupC_nested"))

    # 3. Group E_v6（240 条全新 Astra 极致强化语料：全部反向 + 精选 100 条正向）
    e_val = [x for x in group_e if x["id"] in e_val_ids]
    e_train = [x for x in group_e if x["id"] not in e_val_ids]
    for item in e_val:
        val_rows.append(make_to_dragon_sample(item, "groupE_v6"))
    e_val_plain = list(e_val)
    rng.shuffle(e_val_plain)
    for item in e_val_plain[:8]:
        val_rows.append(make_to_plain_sample(item["id"], "groupE_v6", item["dragon"], item["plain"]))

    for idx, item in enumerate(e_train):
        # 让一半的 workplace+vent 吐槽样本在训练时也暴露于 style="auto"（防 auto 判成 tldr 时错写成“客服您好”）
        if item.get("roleMode") == "vent" and item.get("scene") == "workplace" and idx % 2 == 0:
            item = dict(item, style="auto")
        train_rows.append(make_to_dragon_sample(item, "groupE_v6"))
    e_plain_pool = list(e_train)
    rng.shuffle(e_plain_pool)
    for idx, item in enumerate(e_plain_pool[:105]):
        aggr = "ruthless" if idx % 3 == 0 else "standard"
        train_rows.append(make_to_plain_sample(item["id"], "groupE_v6", item["dragon"], item["plain"], intensity=aggr))

    # 4. Group B_v5（清洗后的高质量标准/满级/轻度纯正 GPT 龙语）
    b_val = [x for x in group_b if x["id"] in b_val_ids]
    b_train = [x for x in group_b if x["id"] not in b_val_ids]
    for item in b_val:
        val_rows.append(make_to_dragon_sample(item, "groupB_v5"))
    b_val_plain = [x for x in b_val if x["aggressiveness"] != "gentle"]
    rng.shuffle(b_val_plain)
    for item in b_val_plain[:6]:
        val_rows.append(make_to_plain_sample(item["id"], "groupB_v5", item["dragon"], item["plain"]))

    for item in b_train:
        train_rows.append(make_to_dragon_sample(item, "groupB_v5"))
    b_plain_pool = list(b_train)
    rng.shuffle(b_plain_pool)
    for idx, item in enumerate(b_plain_pool[:95]):
        aggr = "ruthless" if idx % 4 == 0 else "standard"
        train_rows.append(make_to_plain_sample(item["id"], "groupB_v5", item["dragon"], item["plain"], intensity=aggr))

    # 5. Group D_v5（清洗后的多流派纯正 GPT 龙语）
    d_val = [x for x in group_d if x["id"] in d_val_ids]
    d_train = [x for x in group_d if x["id"] not in d_val_ids]
    for item in d_val:
        val_rows.append(make_to_dragon_sample(item, "groupD_v5"))
    d_val_plain = [x for x in d_val if x["aggressiveness"] != "gentle"]
    rng.shuffle(d_val_plain)
    for item in d_val_plain[:6]:
        val_rows.append(make_to_plain_sample(item["id"], "groupD_v5", item["dragon"], item["plain"]))

    for item in d_train:
        train_rows.append(make_to_dragon_sample(item, "groupD_v5"))
    d_plain_pool = list(d_train)
    rng.shuffle(d_plain_pool)
    for idx, item in enumerate(d_plain_pool[:90]):
        aggr = "ruthless" if idx % 4 == 0 else "standard"
        train_rows.append(make_to_plain_sample(item["id"], "groupD_v5", item["dragon"], item["plain"], intensity=aggr))

    rng.shuffle(train_rows)
    rng.shuffle(val_rows)
    validate_samples(train_rows, val_rows)

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    for name, rows in (("train", train_rows), ("val", val_rows)):
        (OUT_DIR / f"{name}.jsonl").write_text(
            "\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n",
            encoding="utf-8",
        )

    write_imatrix_calib(train_rows, val_rows, OUT_DIR / "imatrix_calib.txt", rng)

    summary = {}
    for name, rows in (("train", train_rows), ("val", val_rows)):
        to_plain = [r for r in rows if r["direction"] == "to_plain"]
        to_dragon = [r for r in rows if r["direction"] == "to_dragon"]
        by_aggr = {}
        for k in ("gentle", "standard", "ruthless"):
            sub = [r for r in to_dragon if r["aggressiveness"] == k]
            if sub:
                by_aggr[k] = {"count": len(sub), "avgOutChars": round(sum(r["outputChars"] for r in sub) / len(sub), 1)}
        summary[name] = {
            "total": len(rows),
            "to_plain": len(to_plain),
            "to_dragon": len(to_dragon),
            "toDragonByAggr": by_aggr,
            "sourceGroups": {f"{d}:{g}": c for (d, g), c in Counter((r["direction"], r["sourceGroup"]) for r in rows).items()},
            "avgPlainInChars": round(sum(r["inputChars"] for r in to_plain) / len(to_plain), 1),
            "avgPlainOutChars": round(sum(r["outputChars"] for r in to_plain) / len(to_plain), 1),
            "avgDragonInChars": round(sum(r["inputChars"] for r in to_dragon) / len(to_dragon), 1),
            "avgDragonOutChars": round(sum(r["outputChars"] for r in to_dragon) / len(to_dragon), 1),
        }
    (OUT_DIR / "manifest.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
