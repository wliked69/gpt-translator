"""构建 v7 纯血【《像ChatGPT一样说话》冰冷学术叠甲梗图腔】双师数据集。

关键架构决策：
1. 反向「人转龙」100% 纯血使用 v7_academic_dragon.json（600 条冰冷学术/公文叠甲梗图腔 + ChatGPT 端水人机腔），
   彻底剔除 v5/v6 的文青散文腔与旧版 C 组俏皮段子，杜绝风格稀释！
2. 正向「龙转人」完整保留 groupA（中英全场景脱水）+ groupC_nested（套娃剥骨）+ v7 冰冷学术龙语反译，
   稳守极速、精准、零漏硬条件的脱水能力！
3. 全量保护所有野生盲测题与 verify_9b_gguf.py 26 题，确保 0 泄露公平评测！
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
from finetune.generate_v7_academic import BANNED_WORDS, HALLUCINATION_FORBIDDEN, is_wild_overlap

SEED = 20261231
OUT_DIR = HERE / "dataset_v7"

A_VAL_QUOTA = {
    "tech_subtle": 3, "medical": 2, "finance": 2, "legal": 2,
    "workplace": 2, "refusal": 2, "service": 2, "english": 3,
}
C_VAL_QUOTA = {"nested_hedge": 3, "academic_bloat": 3, "corporate_spin": 3, "roundabout_verdict": 3}
V7_VAL_QUOTA = {"general": 11, "workplace": 7, "medical": 6, "finance": 4, "legal": 4, "refusal": 4}
TRAP_ROLE_VAL_QUOTA = {"question": 2, "command": 2, "social": 2, "fact": 2}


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
    raw_v7 = json.loads((HERE / "v7_academic_dragon.json").read_text(encoding="utf-8"))["groupV7"]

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
        }
        for r in raw_c
        if not is_wild_overlap(r["dragon"]) and not is_wild_overlap(raw_trans_c[r["id"]])
    ]
    group_v7 = []
    for r in raw_v7:
        plain = r["plain"].strip()
        dragon = r["dragon"].strip()
        if is_wild_overlap(plain) or is_wild_overlap(dragon):
            continue
        if has_hallucination(plain, dragon):
            continue
        group_v7.append({
            "id": r["id"],
            "scene": r["scene"],
            "style": r["style"],
            "aggressiveness": r["aggressiveness"],
            "roleMode": r.get("roleMode", "vent"),
            "plain": plain,
            "dragon": dragon,
        })
    return group_a, group_c, group_v7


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


def sample_val_ids(items, key_field, quotas, rng):
    by_key = defaultdict(list)
    for x in items:
        by_key[x[key_field]].append(x)
    picked_ids = set()
    for k, q in quotas.items():
        pool = list(by_key[k])
        rng.shuffle(pool)
        picked = []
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
            if row["direction"] == "to_dragon":
                for w in BANNED_WORDS:
                    if w in ans:
                        buzz_hits.append((row["id"], w))
    if buzz_hits:
        raise RuntimeError(f"反向龙语命中禁词: {buzz_hits[:10]}")


def write_imatrix_calib(train_rows, val_rows, out_path, rng):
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
    group_a, group_c, group_v7 = load_sources()
    print(f"Loaded v7 sources: A={len(group_a)}, C_plain_only={len(group_c)}, V7_pure_academic={len(group_v7)}")

    a_val_ids = sample_val_ids(group_a, "tag", A_VAL_QUOTA, rng)
    c_val_ids = sample_val_ids(group_c, "category", C_VAL_QUOTA, rng)
    v7_base = [x for x in group_v7 if x.get("roleMode") not in TRAP_ROLE_VAL_QUOTA]
    v7_traps = [x for x in group_v7 if x.get("roleMode") in TRAP_ROLE_VAL_QUOTA]
    v7_val_ids = sample_val_ids(v7_base, "scene", V7_VAL_QUOTA, rng)
    v7_val_ids |= sample_val_ids(v7_traps, "roleMode", TRAP_ROLE_VAL_QUOTA, rng)

    val_rows = []
    train_rows = []

    # 1. Group A（中英全场景正向脱水）
    for idx, item in enumerate(group_a):
        if item["id"] in a_val_ids:
            val_rows.append(make_to_plain_sample(item["id"], "groupA", item["dragon"], item["plain"]))
        else:
            aggr = "ruthless" if idx % 4 == 0 else "standard"
            train_rows.append(make_to_plain_sample(item["id"], "groupA", item["dragon"], item["plain"], intensity=aggr))

    # 2. Group C（仅用于正向脱水，绝不污染反向冰冷学术纯度！）
    for idx, item in enumerate(group_c):
        if item["id"] in c_val_ids:
            val_rows.append(make_to_plain_sample(item["id"], "groupC_nested", item["dragon"], item["plain"]))
        else:
            aggr = "ruthless" if idx % 3 == 0 else "standard"
            train_rows.append(make_to_plain_sample(item["id"], "groupC_nested", item["dragon"], item["plain"], intensity=aggr))

    # 3. Group V7（100% 纯血冰冷学术叠甲梗图腔：全部反向 + 精选 240 条正向反译）
    v7_val = [x for x in group_v7 if x["id"] in v7_val_ids]
    v7_train = [x for x in group_v7 if x["id"] not in v7_val_ids]

    for item in v7_val:
        val_rows.append(make_to_dragon_sample(item, "groupV7_academic"))
    v7_val_plain = [x for x in v7_val if x["aggressiveness"] != "gentle"]
    rng.shuffle(v7_val_plain)
    for item in v7_val_plain[:20]:
        val_rows.append(make_to_plain_sample(item["id"], "groupV7_academic", item["dragon"], item["plain"]))

    for idx, item in enumerate(v7_train):
        # 让一半 workplace+vent 吐槽以及一半防对话陷阱题暴露给 style="auto"，确保实际生产 auto 路由零对话漂移
        if (item.get("roleMode") == "vent" and item.get("scene") == "workplace" and idx % 2 == 0) or (
            item.get("roleMode") in TRAP_ROLE_VAL_QUOTA and idx % 2 == 0
        ):
            item = dict(item, style="auto")
        train_rows.append(make_to_dragon_sample(item, "groupV7_academic"))

    # 优先把约一半防对话陷阱题也纳入正向「龙转人」，训练模型把龙语问句/指令原样脱水为白话问句/指令而不回答！
    trap_plain_pool = [x for x in v7_train if x.get("roleMode") in TRAP_ROLE_VAL_QUOTA]
    rng.shuffle(trap_plain_pool)
    selected_trap_plain = trap_plain_pool[:28]
    selected_ids = {x["id"] for x in selected_trap_plain}
    v7_plain_pool = [x for x in v7_train if x["aggressiveness"] != "gentle" and x["id"] not in selected_ids]
    rng.shuffle(v7_plain_pool)
    for idx, item in enumerate(selected_trap_plain + v7_plain_pool[:150]):
        aggr = "ruthless" if idx % 3 == 0 else "standard"
        train_rows.append(make_to_plain_sample(item["id"], "groupV7_academic", item["dragon"], item["plain"], intensity=aggr))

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
            "toDragonByStyle": dict(Counter(r["style"] for r in to_dragon)),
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
