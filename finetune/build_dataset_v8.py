"""构建 v8 终极【双向往返闭环 · 零对话冰冷学术叠甲 + 无损精准龙转人】数据集。

相对 v7 的核心质变：
1. 反向「人转龙」：100% 纯血 v7_academic_dragon (381) + v8_roundtrip_dragon 双向组 (100) ≈ 481 条，
   继续保持 0 对话、0 脑补、冰冷学术叠甲梗图腔，并强化多句复合句与多数字条件的保真度；
2. 正向「龙转人」（本次核心跃升！）：
   - 100% 全量纳入 v7_academic_dragon (381) + v8_roundtrip_dragon 双向组 (100) 全部三档 (gentle/standard/ruthless)
     反译，彻底让模型吃透自己生成的每一种冰冷学术叠甲并精准脱骨还原原句！
   - 纳入 v8 长段高保真反译专项 (20 条，含中文 380 字套娃与英文长段) 专治长文丢后半段/丢数字！
   - 保留 groupC_nested (100 条) 套娃精准剥骨给 standard 档；
   - 关键修复：将早期偏电报体的 groupA (v3_antigravity_ultra_plain，平均 23 字刀削版) 严格分配给
     aggressiveness="ruthless"（极致脱骨档），不再污染默认的 standard（完整自然直白人话）档位！
3. 全量采用新版龙转人提示词（强制 auto->plain 完整直白人话 + 过滤假学术条件句），与桌面/安卓代码字节级一致！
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

SEED = 20270102
OUT_DIR = HERE / "dataset_v8"

A_VAL_QUOTA = {
    "tech_subtle": 2, "medical": 2, "finance": 2, "legal": 2,
    "workplace": 2, "refusal": 2, "service": 2, "english": 2,
}
C_VAL_QUOTA = {"nested_hedge": 3, "academic_bloat": 3, "corporate_spin": 3, "roundabout_verdict": 3}
BI_VAL_QUOTA = {"general": 12, "workplace": 8, "medical": 6, "finance": 5, "legal": 5, "refusal": 4}
TRAP_ROLE_VAL_QUOTA = {"question": 3, "command": 2, "social": 2, "fact": 2}
LONG_VAL_COUNT = 4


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
    raw_v8 = json.loads((HERE / "v8_roundtrip_dragon.json").read_text(encoding="utf-8"))

    group_a = [
        {"id": r["id"], "tag": r["tag"], "dragon": r["dragon"].strip(), "plain": raw_trans_a[r["id"]].strip()}
        for r in raw_main["groupA"]
        if not is_wild_overlap(r["dragon"]) and not is_wild_overlap(raw_trans_a[r["id"]])
    ]
    group_c = [
        {"id": r["id"], "category": r["category"], "dragon": r["dragon"].strip(), "plain": raw_trans_c[r["id"]].strip()}
        for r in raw_c
        if not is_wild_overlap(r["dragon"]) and not is_wild_overlap(raw_trans_c[r["id"]])
    ]
    group_bi = []
    for src_tag, items in (("v7", raw_v7), ("v8", raw_v8.get("roundtripBi", []))):
        for r in items:
            plain = r["plain"].strip()
            dragon = r["dragon"].strip()
            if is_wild_overlap(plain) or is_wild_overlap(dragon):
                continue
            if has_hallucination(plain, dragon):
                continue
            group_bi.append({
                "id": r["id"],
                "origin": src_tag,
                "scene": r["scene"],
                "style": r["style"],
                "aggressiveness": r["aggressiveness"],
                "roleMode": r.get("roleMode", "vent"),
                "plain": plain,
                "dragon": dragon,
            })

    group_long = []
    for r in raw_v8.get("longPlain", []):
        dragon = r["dragon"].strip()
        plain = r["plain"].strip()
        if is_wild_overlap(dragon) or is_wild_overlap(plain):
            continue
        group_long.append({"id": r["id"], "scene": r["scene"], "dragon": dragon, "plain": plain})

    return group_a, group_c, group_bi, group_long


def make_to_plain_sample(item_id, source_group, dragon_text, plain_text, *, intensity="standard"):
    draft = analyze_and_translate(dragon_text, style="auto", aggressiveness=intensity, direction="auto")
    auto_ok = draft["direction"] == "to_plain"
    if not auto_ok:
        draft = analyze_and_translate(dragon_text, style="auto", aggressiveness=intensity, direction="to_plain")
    messages = build_local_model_messages(dragon_text, draft, None)
    messages.append({"role": "assistant", "content": plain_text})
    return {
        "id": f"{item_id}_to_plain_{intensity}",
        "sourceId": item_id,
        "sourceGroup": source_group,
        "direction": "to_plain",
        "autoDirectionMatched": auto_ok,
        "scene": draft["detectedScene"],
        "style": "plain",
        "aggressiveness": intensity,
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
    pool = list(val_rows) + rng.sample(train_rows, min(260, len(train_rows)))
    blocks = []
    for row in pool[:320]:
        s, u, a = (m["content"] for m in row["messages"])
        blocks.append(
            f"<|im_start|>system\n{s}<|im_end|>\n"
            f"<|im_start|>user\n{u}<|im_end|>\n"
            f"<|im_start|>assistant\n<think>\n\n</think>\n\n{a}<|im_end|>\n"
        )
    out_path.write_text("\n".join(blocks), encoding="utf-8")


def main():
    rng = random.Random(SEED)
    group_a, group_c, group_bi, group_long = load_sources()
    print(f"Loaded v8 sources: A={len(group_a)}, C={len(group_c)}, Bi(V7+V8)={len(group_bi)}, LongPlain={len(group_long)}")

    a_val_ids = sample_val_ids(group_a, "tag", A_VAL_QUOTA, rng)
    c_val_ids = sample_val_ids(group_c, "category", C_VAL_QUOTA, rng)
    bi_base = [x for x in group_bi if x.get("roleMode") not in TRAP_ROLE_VAL_QUOTA]
    bi_traps = [x for x in group_bi if x.get("roleMode") in TRAP_ROLE_VAL_QUOTA]
    bi_val_ids = sample_val_ids(bi_base, "scene", BI_VAL_QUOTA, rng)
    bi_val_ids |= sample_val_ids(bi_traps, "roleMode", TRAP_ROLE_VAL_QUOTA, rng)
    rng.shuffle(group_long)
    long_val_ids = {x["id"] for x in group_long[:LONG_VAL_COUNT]}

    train_rows = []
    val_rows = []

    # 1. Group A（刀削极简版：明确归位到 ruthless 极致脱骨档，绝不污染默认的 standard 完整直白人话！）
    for item in group_a:
        target = val_rows if item["id"] in a_val_ids else train_rows
        target.append(make_to_plain_sample(item["id"], "groupA_ruthless", item["dragon"], item["plain"], intensity="ruthless"))

    # 2. Group C（精准剥离套娃留全意：主力喂 standard 档 + 少量 ruthless 档）
    for idx, item in enumerate(group_c):
        if item["id"] in c_val_ids:
            val_rows.append(make_to_plain_sample(item["id"], "groupC_nested", item["dragon"], item["plain"], intensity="standard"))
        else:
            aggr = "ruthless" if idx % 5 == 0 else "standard"
            train_rows.append(make_to_plain_sample(item["id"], "groupC_nested", item["dragon"], item["plain"], intensity=aggr))

    # 3. Group LongPlain（长段中文套娃 + 英文防御长段 -> 完整自然不漏细节人话，全部给 standard 档）
    for item in group_long:
        target = val_rows if item["id"] in long_val_ids else train_rows
        target.append(make_to_plain_sample(item["id"], "groupV8_long_plain", item["dragon"], item["plain"], intensity="standard"))

    # 4. Group Bi（全部 381 条 V7 + 100 条 V8 双向黄金样本：100% 正反双训，彻底打通人→龙→人往返闭环！）
    bi_val = [x for x in group_bi if x["id"] in bi_val_ids]
    bi_train = [x for x in group_bi if x["id"] not in bi_val_ids]

    for item in bi_val:
        grp = f"group{item['origin'].upper()}_bi"
        val_rows.append(make_to_dragon_sample(item, grp))
        # 验证集同步检验全部 100% 往返正向龙转人！
        val_rows.append(make_to_plain_sample(item["id"], grp, item["dragon"], item["plain"], intensity="standard"))

    for idx, item in enumerate(bi_train):
        grp = f"group{item['origin'].upper()}_bi"
        # 反向人转龙：让一半吐槽/防对话陷阱暴露给 style="auto"，贴合生产路由
        rev_item = item
        if (item.get("roleMode") == "vent" and item.get("scene") == "workplace" and idx % 2 == 0) or (
            item.get("roleMode") in TRAP_ROLE_VAL_QUOTA and idx % 2 == 0
        ):
            rev_item = dict(item, style="auto")
        train_rows.append(make_to_dragon_sample(rev_item, grp))

        # 正向龙转人：100% 全量参与！涵盖 standard (主力 75%)、gentle (10%)、ruthless (15%)，确保三档脱水都能剥净学术套壳！
        plain_aggr = "gentle" if idx % 10 == 0 else ("ruthless" if idx % 7 == 0 else "standard")
        train_rows.append(make_to_plain_sample(item["id"], grp, item["dragon"], item["plain"], intensity=plain_aggr))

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
            "toPlainByAggr": dict(Counter(r["aggressiveness"] for r in to_plain)),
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
