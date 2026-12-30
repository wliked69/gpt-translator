"""构建 v5 纯正 GPT 龙语双师数据集（A组常规脱水 + C组套娃双向 + B_v5/D_v5 gpt-6.2-astra 零黑话纯正龙语）。"""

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
from finetune.generate_v5_astra import BANNED_WORDS

SEED = 202612
OUT_DIR = HERE / "dataset_v5"

# 严格保护野生盲测题（来自 train_lora.py WILD_CASES），禁止出现在训练集或验证集
WILD_PROTECTED_SUBSTRINGS = (
    "我已经学会了如何像ChatGPT一样说话",
    "单凭接口响应变慢，还不足以判断是不是必须立刻引入消息队列",
    "如果工伤认定申请超过事故发生后1年才由个人提交",
    "Whether jumping from 300 Mbps to 1000 Mbps",
    "宽带移机已经一周的急切心情",
    "这个方案压根没算预算和工期，今天别发给客户",
    "这周末我真没空，你自己搞吧",
    "退烧药四小时内绝对别重复吃",
    "别借网贷去炒币，杠杆爆仓",
    "今天太累了，不想开这个会",
    "这碗面太咸了，根本没法吃",
    "栖镜湾的首付上限是42万元",
    "North Quay archive opens at 10:45",
    "把雁窗的审稿意见在周二17:20前发我",
    "知棠诊所的复诊时间",
)

A_VAL_QUOTA = {
    "tech_subtle": 3,
    "medical": 2,
    "finance": 2,
    "legal": 2,
    "workplace": 2,
    "refusal": 2,
    "service": 2,
    "english": 3,
}

B_VAL_QUOTA = {
    "workplace": 5,
    "refusal": 4,
    "medical": 4,
    "finance": 4,
    "legal": 3,
    "general": 4,
}

C_VAL_QUOTA = {
    "nested_hedge": 3,
    "academic_bloat": 3,
    "corporate_spin": 3,
    "roundabout_verdict": 3,
}

D_VAL_QUOTA = {
    "general": 6,
    "workplace": 4,
    "refusal": 3,
    "finance": 3,
    "medical": 2,
    "legal": 2,
}


def is_wild_overlap(text):
    norm = "".join(text.split())
    for needle in WILD_PROTECTED_SUBSTRINGS:
        if "".join(needle.split()) in norm:
            return True
    return False


def load_sources():
    raw_main = json.loads((HERE / "v2_gpt_dragon.json").read_text(encoding="utf-8"))
    raw_trans_a = json.loads((HERE / "v3_antigravity_ultra_plain.json").read_text(encoding="utf-8"))["translations"]
    raw_c = json.loads((HERE / "v4_gpt_nested_dragon.json").read_text(encoding="utf-8"))["groupC"]
    raw_trans_c = json.loads((HERE / "v4_antigravity_nested_plain.json").read_text(encoding="utf-8"))["translations"]
    raw_v5 = json.loads((HERE / "v5_astra_dragon.json").read_text(encoding="utf-8"))

    group_a = [
        {"id": r["id"], "tag": r["tag"], "dragon": r["dragon"].strip(), "plain": raw_trans_a[r["id"]].strip()}
        for r in raw_main["groupA"]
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
    ]
    group_b = [
        {
            "id": r["id"],
            "scene": r["scene"],
            "style": r["style"],
            "aggressiveness": r.get("aggressiveness", "standard"),
            "flavor": r.get("flavor", "nested_hedge"),
            "plain": r["plain"].strip(),
            "dragon": r["dragon"].strip(),
        }
        for r in raw_v5["groupB_v5"]
        if not is_wild_overlap(r["plain"]) and not is_wild_overlap(r["dragon"])
    ]
    group_d = [
        {
            "id": r["id"],
            "scene": r["scene"],
            "style": r["style"],
            "aggressiveness": r.get("aggressiveness", "standard"),
            "flavor": r.get("flavor", "nested_hedge"),
            "plain": r["plain"].strip(),
            "dragon": r["dragon"].strip(),
        }
        for r in raw_v5["groupD_v5"]
        if not is_wild_overlap(r["plain"]) and not is_wild_overlap(r["dragon"])
    ]
    return group_a, group_b, group_c, group_d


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
            if row["direction"] == "to_dragon" and row["sourceGroup"] in ("groupB_v5", "groupD_v5"):
                for w in BANNED_WORDS:
                    if w in ans:
                        buzz_hits.append((row["id"], w))
    if buzz_hits:
        raise RuntimeError(f"反向龙语命中禁词: {buzz_hits[:10]}")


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


def write_imatrix_calib(train_rows, val_rows, out_path, rng):
    """生成覆盖中英正反多场景的 llama-imatrix 校准文本（ChatML 无思考格式）。"""
    pool = list(val_rows) + rng.sample(train_rows, min(120, len(train_rows)))
    blocks = []
    for row in pool[:140]:
        s, u, a = (m["content"] for m in row["messages"])
        blocks.append(
            f"<|im_start|>system\n{s}<|im_end|>\n"
            f"<|im_start|>user\n{u}<|im_end|>\n"
            f"<|im_start|>assistant\n<think>\n\n</think>\n\n{a}<|im_end|>\n"
        )
    out_path.write_text("\n".join(blocks), encoding="utf-8")


def main():
    rng = random.Random(SEED)
    group_a, group_b, group_c, group_d = load_sources()
    print(f"Loaded sources: A={len(group_a)}, B_v5={len(group_b)}, C_v4={len(group_c)}, D_v5={len(group_d)}")

    a_val_ids = sample_val_ids(group_a, "tag", A_VAL_QUOTA, rng)
    b_val_ids = sample_val_ids(group_b, "scene", B_VAL_QUOTA, rng)
    c_val_ids = sample_val_ids(group_c, "category", C_VAL_QUOTA, rng)
    d_val_ids = sample_val_ids(group_d, "scene", D_VAL_QUOTA, rng)

    val_rows = []
    train_rows = []

    # 1. Group A（中英全场景正向脱水）
    for idx, item in enumerate(group_a):
        if item["id"] in a_val_ids:
            val_rows.append(make_to_plain_sample(item["id"], "groupA", item["dragon"], item["plain"]))
        else:
            aggr = "ruthless" if idx % 4 == 0 else "standard"
            train_rows.append(make_to_plain_sample(item["id"], "groupA", item["dragon"], item["plain"], intensity=aggr))

    # 2. Group C（绝品嵌套叠甲，正反双向全收！）
    for idx, item in enumerate(group_c):
        c_rev = {
            "id": item["id"],
            "plain": item["seedCore"],
            "dragon": item["dragon"],
            "style": "sharp" if idx % 2 == 0 else "plain",
            "aggressiveness": "ruthless",
        }
        if item["id"] in c_val_ids:
            val_rows.append(make_to_plain_sample(item["id"], "groupC_nested", item["dragon"], item["plain"]))
            val_rows.append(make_to_dragon_sample(c_rev, "groupC_nested"))
        else:
            aggr = "ruthless" if idx % 3 == 0 else "standard"
            train_rows.append(make_to_plain_sample(item["id"], "groupC_nested", item["dragon"], item["plain"], intensity=aggr))
            train_rows.append(make_to_dragon_sample(c_rev, "groupC_nested"))

    # 3. Group B_v5（250 条重写纯正 GPT 龙语）
    b_val_items = [x for x in group_b if x["id"] in b_val_ids]
    b_train_items = [x for x in group_b if x["id"] not in b_val_ids]
    for item in b_val_items:
        val_rows.append(make_to_dragon_sample(item, "groupB_v5"))
    b_val_plain = [x for x in b_val_items if x["aggressiveness"] != "gentle"]
    rng.shuffle(b_val_plain)
    for item in b_val_plain[:8]:
        val_rows.append(make_to_plain_sample(item["id"], "groupB_v5", item["dragon"], item["plain"]))

    for item in b_train_items:
        train_rows.append(make_to_dragon_sample(item, "groupB_v5"))
    b_short = [x for x in b_train_items if len(x["plain"]) <= 16]
    b_rest = [x for x in b_train_items if len(x["plain"]) > 16]
    rng.shuffle(b_rest)
    for idx, item in enumerate((b_short + b_rest)[:135]):
        aggr = "ruthless" if idx % 4 == 0 else "standard"
        train_rows.append(make_to_plain_sample(item["id"], "groupB_v5", item["dragon"], item["plain"], intensity=aggr))

    # 4. Group D_v5（~196 条全新多流派纯正 GPT 龙语）
    d_val_items = [x for x in group_d if x["id"] in d_val_ids]
    d_train_items = [x for x in group_d if x["id"] not in d_val_ids]
    for item in d_val_items:
        val_rows.append(make_to_dragon_sample(item, "groupD_v5"))
    d_val_plain = [x for x in d_val_items if x["aggressiveness"] != "gentle"]
    rng.shuffle(d_val_plain)
    for item in d_val_plain[:8]:
        val_rows.append(make_to_plain_sample(item["id"], "groupD_v5", item["dragon"], item["plain"]))

    for item in d_train_items:
        train_rows.append(make_to_dragon_sample(item, "groupD_v5"))
    d_short = [x for x in d_train_items if len(x["plain"]) <= 16]
    d_rest = [x for x in d_train_items if len(x["plain"]) > 16]
    rng.shuffle(d_rest)
    for idx, item in enumerate((d_short + d_rest)[:115]):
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
        summary[name] = {
            "total": len(rows),
            "to_plain": len(to_plain),
            "to_dragon": len(to_dragon),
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
