"""构建 v4 终极双师数据集（常规问答A + 满级龙语B_v3 + 套娃叠甲假否定专项C）。"""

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

SEED = 202606
OUT_DIR = HERE / "dataset_v4"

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


def load_sources():
    raw_main = json.loads((HERE / "v2_gpt_dragon.json").read_text(encoding="utf-8"))
    raw_trans_a = json.loads((HERE / "v3_antigravity_ultra_plain.json").read_text(encoding="utf-8"))["translations"]
    raw_b3 = json.loads((HERE / "v3_gpt_heavy_dragon.json").read_text(encoding="utf-8"))["groupB_v3"]
    raw_c = json.loads((HERE / "v4_gpt_nested_dragon.json").read_text(encoding="utf-8"))["groupC"]
    raw_trans_c = json.loads((HERE / "v4_antigravity_nested_plain.json").read_text(encoding="utf-8"))["translations"]

    group_a = [
        {"id": r["id"], "tag": r["tag"], "dragon": r["dragon"].strip(), "plain": raw_trans_a[r["id"]].strip()}
        for r in raw_main["groupA"]
    ]
    group_b = [
        {"id": r["id"], "scene": r["scene"], "style": r["style"], "aggressiveness": r.get("aggressiveness", "standard"),
         "plain": r["plain"].strip(), "dragon": r["dragon"].strip()}
        for r in raw_b3
    ]
    group_c = [
        {"id": r["id"], "category": r["category"], "dragon": r["dragon"].strip(), "plain": raw_trans_c[r["id"]].strip()}
        for r in raw_c
    ]
    return group_a, group_b, group_c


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
    for split_name, rows in (("train", train_rows), ("val", val_rows)):
        for row in rows:
            msgs = row["messages"]
            if [m["role"] for m in msgs] != ["system", "user", "assistant"]:
                raise RuntimeError(f"{split_name} {row['id']} 角色格式错")
            ans = msgs[2]["content"]
            if not ans.strip() or re.search(r"</?\s*think\s*>", ans, re.I):
                raise RuntimeError(f"{split_name} {row['id']} 译文异常")


def main():
    rng = random.Random(SEED)
    group_a, group_b, group_c = load_sources()

    # 1. A 组验证 ID (18条)
    a_by_tag = defaultdict(list)
    for item in group_a:
        a_by_tag[item["tag"]].append(item)
    a_val_ids = {x["id"] for tag, q in A_VAL_QUOTA.items() for x in rng.sample(a_by_tag[tag], q)}

    # 2. B_v3 验证 ID (24条，严格不进训练集)
    b_by_scene = defaultdict(list)
    for item in group_b:
        b_by_scene[item["scene"]].append(item)
    b_val_ids = set()
    for scene, quota in B_VAL_QUOTA.items():
        pool = list(b_by_scene[scene])
        rng.shuffle(pool)
        picked = []
        short_cand = next((x for x in pool if len(x["plain"]) <= 14), None)
        if short_cand:
            picked.append(short_cand)
        for aggr in ("gentle", "ruthless", "standard"):
            cand = next((x for x in pool if x["aggressiveness"] == aggr and x not in picked), None)
            if cand and len(picked) < quota:
                picked.append(cand)
        for x in pool:
            if len(picked) >= quota:
                break
            if x not in picked:
                picked.append(x)
        b_val_ids.update(x["id"] for x in picked)

    # 3. C 组验证 ID (12条，覆盖4类套娃各3条)
    c_by_cat = defaultdict(list)
    for item in group_c:
        c_by_cat[item["category"]].append(item)
    c_val_ids = {x["id"] for cat, q in C_VAL_QUOTA.items() for x in rng.sample(c_by_cat[cat], q)}

    # 4. 组装验证集 (36 正 + 24 反 = 60条)
    val_rows = []
    for item in group_a:
        if item["id"] in a_val_ids:
            val_rows.append(make_to_plain_sample(item["id"], "groupA", item["dragon"], item["plain"]))
    for item in group_c:
        if item["id"] in c_val_ids:
            val_rows.append(make_to_plain_sample(item["id"], "groupC_nested", item["dragon"], item["plain"]))
    b_val_items = [x for x in group_b if x["id"] in b_val_ids]
    for item in b_val_items:
        val_rows.append(make_to_dragon_sample(item))
    b_val_plain = [x for x in b_val_items if x["aggressiveness"] != "gentle"]
    rng.shuffle(b_val_plain)
    for item in b_val_plain[:6]:
        val_rows.append(make_to_plain_sample(item["id"], "groupB_v3", item["dragon"], item["plain"]))

    # 5. 组装训练集
    train_rows = []
    for idx, item in enumerate(x for x in group_a if x["id"] not in a_val_ids):
        aggr = "ruthless" if idx % 4 == 0 else "standard"
        train_rows.append(make_to_plain_sample(item["id"], "groupA", item["dragon"], item["plain"], intensity=aggr))
    for idx, item in enumerate(x for x in group_c if x["id"] not in c_val_ids):
        aggr = "ruthless" if idx % 3 == 0 else "standard"
        train_rows.append(make_to_plain_sample(item["id"], "groupC_nested", item["dragon"], item["plain"], intensity=aggr))

    b_train_items = [x for x in group_b if x["id"] not in b_val_ids]
    for item in b_train_items:
        train_rows.append(make_to_dragon_sample(item))

    b_short = [x for x in b_train_items if len(x["plain"]) <= 15]
    b_rest = [x for x in b_train_items if len(x["plain"]) > 15]
    rng.shuffle(b_rest)
    for idx, item in enumerate((b_short + b_rest)[:140]):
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

    c_auto_ok = sum(r["autoDirectionMatched"] for r in train_rows + val_rows if r["sourceGroup"] == "groupC_nested")
    summary = {"groupC_autoDirectionOk": f"{c_auto_ok}/100"}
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
