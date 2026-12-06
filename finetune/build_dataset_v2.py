"""构建 v2 异构双师蒸馏数据集（GPT-6.2-Sol 说真龙语 × Antigravity 亲译极简人话）。"""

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

SEED = 202604
OUT_DIR = HERE / "dataset_v2"

# A 组按 tag 分层抽取 18 条进入验证集（含 3 条英文原厂龙语）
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

# B 组（原 130 + 补充 90 = 220 条）按场景分层抽取 24 个独立 ID 进入验证集
# 这些 ID 严格与训练集零重叠（其正/反向样本均不会出现在 train.jsonl 中）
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
    raw_extra = json.loads((HERE / "v2_gpt_dragon_b_extra.json").read_text(encoding="utf-8"))
    raw_trans = json.loads((HERE / "v2_antigravity_translations.json").read_text(encoding="utf-8"))["translations"]

    group_a = []
    for row in raw_main["groupA"]:
        item_id = row["id"]
        if item_id not in raw_trans:
            raise ValueError(f"缺少 {item_id} 的亲笔译文")
        group_a.append({
            "id": item_id,
            "tag": row["tag"],
            "dragon": row["dragon"].strip(),
            "plain": raw_trans[item_id].strip(),
        })

    group_b = []
    for row in raw_main["groupB"]:
        group_b.append({
            "id": row["id"],
            "scene": row["scene"],
            "style": row["style"],
            "aggressiveness": "standard",
            "plain": row["plain"].strip(),
            "dragon": row["dragon"].strip(),
        })
    for row in raw_extra["groupB_extra"]:
        group_b.append({
            "id": row["id"],
            "scene": row["scene"],
            "style": row["style"],
            "aggressiveness": row["aggressiveness"],
            "plain": row["plain"].strip(),
            "dragon": row["dragon"].strip(),
        })
    return group_a, group_b


def make_to_plain_sample(item_id, source_group, dragon_text, plain_text, *, intensity="standard"):
    # 使用真实桌面端自动解析流程（若极少数隐蔽龙语自动未命中，回落显式 to_plain）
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
    # 反向风格和强度对齐数据标注，场景由线上 detect_scene 实时解析，确保与桌面端推理零漂移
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
        "sourceGroup": "groupB",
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
    overlap_sid = train_sids & val_sids
    if overlap_sid:
        raise RuntimeError(f"训练与验证存在 sourceId 泄露: {sorted(overlap_sid)[:10]}")

    train_inputs = {r["messages"][1]["content"] for r in train_rows}
    val_inputs = {r["messages"][1]["content"] for r in val_rows}
    overlap_in = train_inputs & val_inputs
    if overlap_in:
        raise RuntimeError(f"训练与验证存在输入原文泄露: {len(overlap_in)} 条")

    for split_name, rows in (("train", train_rows), ("val", val_rows)):
        for row in rows:
            msgs = row["messages"]
            if [m["role"] for m in msgs] != ["system", "user", "assistant"]:
                raise RuntimeError(f"{split_name} {row['id']} 角色格式错误")
            ans = msgs[2]["content"]
            if not ans.strip():
                raise RuntimeError(f"{split_name} {row['id']} 译文为空")
            if re.search(r"</?\s*think\s*>", ans, re.I):
                raise RuntimeError(f"{split_name} {row['id']} 含 think 标签")
            if ans.lstrip().startswith("{") and ans.rstrip().endswith("}"):
                raise RuntimeError(f"{split_name} {row['id']} 误含 JSON 外壳")


def main():
    rng = random.Random(SEED)
    group_a, group_b = load_sources()

    # 1. 分层抽取 A 组验证 ID
    a_by_tag = defaultdict(list)
    for item in group_a:
        a_by_tag[item["tag"]].append(item)
    a_val_ids = set()
    for tag, quota in A_VAL_QUOTA.items():
        pool = a_by_tag[tag]
        picked = rng.sample(pool, quota)
        a_val_ids.update(x["id"] for x in picked)

    # 2. 分层抽取 B 组验证 ID（优先保证同时覆盖 gentle/standard/ruthless 和各风格）
    b_by_scene = defaultdict(list)
    for item in group_b:
        b_by_scene[item["scene"]].append(item)
    b_val_ids = set()
    for scene, quota in B_VAL_QUOTA.items():
        pool = list(b_by_scene[scene])
        rng.shuffle(pool)
        # 确保每个场景验证集尽量同时涵盖不同强度
        picked = []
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

    # 3. 构造验证集（24 正向 + 24 反向 = 48 条）
    val_rows = []
    for item in group_a:
        if item["id"] in a_val_ids:
            val_rows.append(make_to_plain_sample(item["id"], "groupA", item["dragon"], item["plain"]))

    b_val_items = [item for item in group_b if item["id"] in b_val_ids]
    for item in b_val_items:
        val_rows.append(make_to_dragon_sample(item))
    # 从 B 验证池选 6 条较长（非 gentle）的重写龙语作为正向验证（涵盖职场高情商回译），补齐 24 条正向
    b_val_for_plain = [x for x in b_val_items if x["aggressiveness"] != "gentle"]
    rng.shuffle(b_val_for_plain)
    seen_scenes = set()
    picked_b_val_plain = []
    for x in b_val_for_plain:
        if x["scene"] not in seen_scenes and len(picked_b_val_plain) < 6:
            picked_b_val_plain.append(x)
            seen_scenes.add(x["scene"])
    for x in b_val_for_plain:
        if len(picked_b_val_plain) >= 6:
            break
        if x not in picked_b_val_plain:
            picked_b_val_plain.append(x)
    for item in picked_b_val_plain:
        val_rows.append(make_to_plain_sample(item["id"], "groupB", item["dragon"], item["plain"]))

    # 4. 构造训练集
    train_rows = []
    # 4a. A 组剩余 103 条全部做正向 to_plain（其中 20% 同步挂 ruthless 强度，其余 standard，强化极简脱骨）
    a_train_items = [item for item in group_a if item["id"] not in a_val_ids]
    for idx, item in enumerate(a_train_items):
        aggr = "ruthless" if idx % 5 == 0 else "standard"
        train_rows.append(make_to_plain_sample(item["id"], "groupA", item["dragon"], item["plain"], intensity=aggr))

    # 4b. B 组剩余 196 条：全部做反向 to_dragon
    b_train_items = [item for item in group_b if item["id"] not in b_val_ids]
    for item in b_train_items:
        train_rows.append(make_to_dragon_sample(item))

    # 4c. 从 B 组训练池中抽取 135 条（优先 standard/ruthless 较饱满的龙语）也做正向 to_plain
    # 既增强职场高情商/防御重写龙语回译大白话，又保持原厂野生 A 组在正向中占比 ~43%
    b_train_non_gentle = [x for x in b_train_items if x["aggressiveness"] != "gentle"]
    b_train_gentle = [x for x in b_train_items if x["aggressiveness"] == "gentle"]
    rng.shuffle(b_train_non_gentle)
    rng.shuffle(b_train_gentle)
    b_for_plain = (b_train_non_gentle + b_train_gentle)[:135]
    for idx, item in enumerate(b_for_plain):
        aggr = "ruthless" if idx % 5 == 0 else "standard"
        train_rows.append(make_to_plain_sample(item["id"], "groupB", item["dragon"], item["plain"], intensity=aggr))

    rng.shuffle(train_rows)
    rng.shuffle(val_rows)
    validate_samples(train_rows, val_rows)

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    for name, rows in (("train", train_rows), ("val", val_rows)):
        path = OUT_DIR / f"{name}.jsonl"
        path.write_text(
            "\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n",
            encoding="utf-8",
        )

    # 输出详细统计报告
    summary = {}
    for name, rows in (("train", train_rows), ("val", val_rows)):
        to_plain = [r for r in rows if r["direction"] == "to_plain"]
        to_dragon = [r for r in rows if r["direction"] == "to_dragon"]
        summary[name] = {
            "total": len(rows),
            "to_plain": len(to_plain),
            "to_dragon": len(to_dragon),
            "sourceGroups": dict(Counter((r["direction"], r["sourceGroup"]) for r in rows)),
            "scenes_to_plain": dict(Counter(r["scene"] for r in to_plain)),
            "scenes_to_dragon": dict(Counter(r["scene"] for r in to_dragon)),
            "styles_to_plain": dict(Counter(r["style"] for r in to_plain)),
            "styles_to_dragon": dict(Counter(r["style"] for r in to_dragon)),
            "aggr_to_plain": dict(Counter(r["aggressiveness"] for r in to_plain)),
            "aggr_to_dragon": dict(Counter(r["aggressiveness"] for r in to_dragon)),
            "conditionsHintCount": sum(r["hasConditionsHint"] for r in to_plain),
            "avgPlainInChars": round(sum(r["inputChars"] for r in to_plain) / len(to_plain), 1),
            "avgPlainOutChars": round(sum(r["outputChars"] for r in to_plain) / len(to_plain), 1),
            "avgDragonInChars": round(sum(r["inputChars"] for r in to_dragon) / len(to_dragon), 1),
            "avgDragonOutChars": round(sum(r["outputChars"] for r in to_dragon) / len(to_dragon), 1),
        }
    # 将 tuple key 转成字符串便于 json 序列化
    for split in summary.values():
        split["sourceGroups"] = {f"{d}:{g}": c for (d, g), c in split["sourceGroups"].items()}
    (OUT_DIR / "manifest.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
