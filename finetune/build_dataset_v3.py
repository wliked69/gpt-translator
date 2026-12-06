"""构建 v3 极端两极强化双师数据集（正向刀削极简平均~26字 × 反向满级高浓度GPT龙语平均~170字）。"""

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

SEED = 202605
OUT_DIR = HERE / "dataset_v3"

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


def load_sources():
    raw_main = json.loads((HERE / "v2_gpt_dragon.json").read_text(encoding="utf-8"))
    raw_trans = json.loads((HERE / "v3_antigravity_ultra_plain.json").read_text(encoding="utf-8"))["translations"]
    raw_b3 = json.loads((HERE / "v3_gpt_heavy_dragon.json").read_text(encoding="utf-8"))["groupB_v3"]

    group_a = []
    for row in raw_main["groupA"]:
        item_id = row["id"]
        if item_id not in raw_trans:
            raise ValueError(f"缺少 {item_id} 的 v3 极简译文")
        group_a.append({
            "id": item_id,
            "tag": row["tag"],
            "dragon": row["dragon"].strip(),
            "plain": raw_trans[item_id].strip(),
        })

    group_b = []
    for row in raw_b3:
        group_b.append({
            "id": row["id"],
            "scene": row["scene"],
            "style": row["style"],
            "aggressiveness": row.get("aggressiveness", "standard"),
            "plain": row["plain"].strip(),
            "dragon": row["dragon"].strip(),
        })
    return group_a, group_b


def make_to_plain_sample(item_id, source_group, dragon_text, plain_text, *, intensity="standard"):
    draft = analyze_and_translate(dragon_text, style="auto", aggressiveness=intensity, direction="auto")
    if draft["direction"] != "to_plain":
        draft = analyze_and_translate(dragon_text, style="auto", aggressiveness=intensity, direction="to_plain")
    messages = build_local_model_messages(dragon_text, draft, None)
    messages.append({"role": "assistant", "content": plain_text})
    return {
        "id": f"{item_id}_to_plain",
        "sourceId": item_id,
        "sourceGroup": source_group,
        "direction": "to_plain",
        "scene": draft["detectedScene"],
        "style": draft["style"],
        "aggressiveness": draft["aggressiveness"],
        "hasConditionsHint": "待核对的原文要点" in messages[1]["content"],
        "inputChars": count_characters(dragon_text),
        "outputChars": count_characters(plain_text),
        "messages": messages,
    }


def make_to_dragon_sample(item):
    plain_text = item["plain"]
    dragon_text = item["dragon"]
    draft = analyze_and_translate(
        plain_text,
        style=item["style"],
        aggressiveness=item["aggressiveness"],
        direction="to_dragon",
    )
    messages = build_local_model_messages(plain_text, draft, None)
    messages.append({"role": "assistant", "content": dragon_text})
    return {
        "id": f"{item['id']}_to_dragon",
        "sourceId": item["id"],
        "sourceGroup": "groupB_v3",
        "direction": "to_dragon",
        "scene": draft["detectedScene"],
        "style": draft["style"],
        "aggressiveness": draft["aggressiveness"],
        "hasConditionsHint": False,
        "inputChars": count_characters(plain_text),
        "outputChars": count_characters(dragon_text),
        "messages": messages,
    }


def validate_samples(train_rows, val_rows):
    train_sids = {r["sourceId"] for r in train_rows}
    val_sids = {r["sourceId"] for r in val_rows}
    if train_sids & val_sids:
        raise RuntimeError(f"训练与验证存在 sourceId 泄露: {sorted(train_sids & val_sids)[:10]}")
    train_inputs = {r["messages"][1]["content"] for r in train_rows}
    val_inputs = {r["messages"][1]["content"] for r in val_rows}
    if train_inputs & val_inputs:
        raise RuntimeError(f"训练与验证存在输入泄露: {len(train_inputs & val_inputs)} 条")
    for split_name, rows in (("train", train_rows), ("val", val_rows)):
        for row in rows:
            msgs = row["messages"]
            if [m["role"] for m in msgs] != ["system", "user", "assistant"]:
                raise RuntimeError(f"{split_name} {row['id']} 角色格式错误")
            ans = msgs[2]["content"]
            if not ans.strip() or re.search(r"</?\s*think\s*>", ans, re.I):
                raise RuntimeError(f"{split_name} {row['id']} 译文异常")


def main():
    rng = random.Random(SEED)
    group_a, group_b = load_sources()

    # 1. A 组分层抽 18 条入验证集
    a_by_tag = defaultdict(list)
    for item in group_a:
        a_by_tag[item["tag"]].append(item)
    a_val_ids = set()
    for tag, quota in A_VAL_QUOTA.items():
        a_val_ids.update(x["id"] for x in rng.sample(a_by_tag[tag], quota))

    # 2. B_v3 组按场景分层抽 24 个独立 ID 入验证集（兼顾超短句和各强度）
    b_by_scene = defaultdict(list)
    for item in group_b:
        b_by_scene[item["scene"]].append(item)
    b_val_ids = set()
    for scene, quota in B_VAL_QUOTA.items():
        pool = list(b_by_scene[scene])
        rng.shuffle(pool)
        picked = []
        # 优先每个场景放 1 条超短句 (<=14字) + 不同强度
        short_cand = next((x for x in pool if len(x["plain"]) <= 14), None)
        if short_cand:
            picked.append(short_cand)
        for target_aggr in ("gentle", "ruthless", "standard"):
            cand = next((x for x in pool if x["aggressiveness"] == target_aggr and x not in picked), None)
            if cand and len(picked) < quota:
                picked.append(cand)
        for x in pool:
            if len(picked) >= quota:
                break
            if x not in picked:
                picked.append(x)
        b_val_ids.update(x["id"] for x in picked)

    # 3. 构造验证集 (24 正 + 24 反 = 48)
    val_rows = []
    for item in group_a:
        if item["id"] in a_val_ids:
            val_rows.append(make_to_plain_sample(item["id"], "groupA", item["dragon"], item["plain"]))

    b_val_items = [item for item in group_b if item["id"] in b_val_ids]
    for item in b_val_items:
        val_rows.append(make_to_dragon_sample(item))

    b_val_for_plain = [x for x in b_val_items if x["aggressiveness"] != "gentle"]
    rng.shuffle(b_val_for_plain)
    for item in b_val_for_plain[:6]:
        val_rows.append(make_to_plain_sample(item["id"], "groupB_v3", item["dragon"], item["plain"]))

    # 4. 构造训练集
    train_rows = []
    # 4a. A 组剩余 103 条全部做正向（25% 标 ruthless 强化脱骨）
    a_train_items = [item for item in group_a if item["id"] not in a_val_ids]
    for idx, item in enumerate(a_train_items):
        aggr = "ruthless" if idx % 4 == 0 else "standard"
        train_rows.append(make_to_plain_sample(item["id"], "groupA", item["dragon"], item["plain"], intensity=aggr))

    # 4b. B_v3 剩余 226 条全部做反向（满级高浓度 GPT 龙语！）
    b_train_items = [item for item in group_b if item["id"] not in b_val_ids]
    for item in b_train_items:
        train_rows.append(make_to_dragon_sample(item))

    # 4c. 从 B_v3 训练池挑 155 条也做正向（优先含全部超短大白话，教会模型敢把 180 字重度龙语砍回 8 字大白话！）
    b_short = [x for x in b_train_items if len(x["plain"]) <= 15]
    b_rest = [x for x in b_train_items if len(x["plain"]) > 15]
    rng.shuffle(b_rest)
    b_for_plain = (b_short + b_rest)[:155]
    for idx, item in enumerate(b_for_plain):
        aggr = "ruthless" if idx % 4 == 0 else "standard"
        train_rows.append(make_to_plain_sample(item["id"], "groupB_v3", item["dragon"], item["plain"], intensity=aggr))

    rng.shuffle(train_rows)
    rng.shuffle(val_rows)
    validate_samples(train_rows, val_rows)

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    for name, rows in (("train", train_rows), ("val", val_rows)):
        (OUT_DIR / f"{name}.jsonl").write_text(
            "\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n",
            encoding="utf-8",
        )

    summary = {}
    for name, rows in (("train", train_rows), ("val", val_rows)):
        to_plain = [r for r in rows if r["direction"] == "to_plain"]
        to_dragon = [r for r in rows if r["direction"] == "to_dragon"]
        summary[name] = {
            "total": len(rows),
            "to_plain": len(to_plain),
            "to_dragon": len(to_dragon),
            "sourceGroups": {f"{d}:{g}": c for (d, g), c in Counter((r["direction"], r["sourceGroup"]) for r in rows).items()},
            "styles_to_dragon": dict(Counter(r["style"] for r in to_dragon)),
            "aggr_to_dragon": dict(Counter(r["aggressiveness"] for r in to_dragon)),
            "avgPlainInChars": round(sum(r["inputChars"] for r in to_plain) / len(to_plain), 1),
            "avgPlainOutChars": round(sum(r["outputChars"] for r in to_plain) / len(to_plain), 1),
            "avgDragonInChars": round(sum(r["inputChars"] for r in to_dragon) / len(to_dragon), 1),
            "avgDragonOutChars": round(sum(r["outputChars"] for r in to_dragon) / len(to_dragon), 1),
        }
    (OUT_DIR / "manifest.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
