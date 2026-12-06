"""界面、历史列表与 Markdown 报告共用的中文译稿格式。"""

from string import punctuation

from .patterns import CATEGORIES, CATEGORY_BY_ID


STYLE_NAMES = {"plain": "直白人话", "sharp": "锐评嘴替", "tldr": "极简 TL;DR"}
INTENSITY_NAMES = {"gentle": "温和去水", "standard": "标准直译", "ruthless": "极致脱骨"}
DIRECTION_NAMES = {"auto": "自动识别", "to_plain": "龙语 → 人话", "to_dragon": "人话 → 龙语"}
STYLE_NAMES_BY_DIRECTION = {
    "to_plain": STYLE_NAMES | {"tldr": "极简要点"},
    "to_dragon": {"plain": "标准 GPT 腔", "sharp": "满级太极宗师", "tldr": "职场高情商"},
}
INTENSITY_NAMES_BY_DIRECTION = {
    "to_plain": INTENSITY_NAMES,
    "to_dragon": {"gentle": "微醺叠甲", "standard": "标准龙语", "ruthless": "满级注水"},
}
MODE_NAMES = {"local": "本地极速", "local_model": "内置小模型 (CPU)", "codex": "本机 Codex", "llm": "自定义 API"}
ACTION_NAMES = {"removed": "已去除", "simplified": "已精简", "decoded": "已拆解"}
PARAMETERS = ("direction", "style", "aggressiveness", "mode", "codex_model", "codex_effort",
              "codex_timeout_sec", "local_model_path", "local_model_timeout_sec", "fallback_to_local", "base_url", "model")


def engine_caption(result):
    meta = result.get("meta", {})
    provider = meta.get("provider", result.get("engine", "local"))
    parts = [MODE_NAMES.get("llm" if provider == "openai-compatible" else provider, provider)]
    if meta.get("model"):
        parts.append(meta["model"])
    if meta.get("effort"):
        parts.append(meta["effort"])
    elapsed = meta.get("durationMs", 0)
    parts.append(f"{elapsed} 毫秒" if elapsed < 1000 else f"{elapsed / 1000:.1f} 秒")
    return " · ".join(parts)


_ESCAPES = str.maketrans({**{c: "\\" + c for c in punctuation}, "&": "&amp;", "<": "&lt;", ">": "&gt;"})


def _literal(value):
    # 一次转义原稿、译文和模型批注中的 HTML 与 Markdown 标点，保留用户的换行。
    return str(value).replace("\r\n", "\n").replace("\r", "\n").translate(_ESCAPES)


def _quote(value):
    return "\n".join("> " + line for line in _literal(value).split("\n"))


def markdown_report(result):
    metrics = result["metrics"]
    direction = result.get("direction", "to_plain")
    reverse = direction == "to_dragon"
    process = "注水" if reverse else "脱水"
    ratio = metrics["expansionRatio"] if reverse else metrics["compressionRatio"]
    parts = [
        f"# GPT 龙语翻译器 · {process}报告", "", f"## {process}诊断", "",
        f"龙语浓度 {metrics['dragonScore']}/100 · {_literal(metrics['dragonLevel'])}",
        f"{metrics['originalChars']} 字 → {metrics['translatedChars']} 字 · {process}率 {ratio}%",
        " · ".join(f"{c['shortLabel']} {metrics['categoryCounts'][c['id']]}" for c in CATEGORIES),
        " · ".join((DIRECTION_NAMES[direction], STYLE_NAMES_BY_DIRECTION[direction][result["style"]],
                    INTENSITY_NAMES_BY_DIRECTION[direction][result["aggressiveness"]], _literal(engine_caption(result)))),
    ]
    if result.get("autoReason"):
        parts.extend(("", "## 智能判定", "", _quote(result["autoReason"])))
    if result.get("warnings") or result.get("fallbackUsed"):
        parts.extend(("", "## 引擎提示", "", _quote("\n".join(result.get("warnings", [])) or "已降级为本地译稿。")))
    parts.extend(("", "## 一句话润色说明" if reverse else "## 一句话人话", "", _quote(result["oneLiner"]),
                  "", "## 完整龙语译文" if reverse else "## 完整人话译文", "", _quote(result["translatedText"]),
                  "", "## 保留的核心事实" if reverse else "## 榨干后的真干货", ""))
    for index, point in enumerate(result["keyPoints"], 1):
        parts.append(f"{index}. " + _literal(point).replace("\n", "\n   "))
    parts.extend(("", "## 译文中的防御套路" if reverse else "## 防御套路潜台词拆解", ""))
    for note in result["decodedNotes"]:
        label = CATEGORY_BY_ID[note["category"]]["label"]
        parts.extend((f"**{label}**", "", _quote(note["originalSnippet"]), "", _quote(note["plainMeaning"]), ""))
    if not result["decodedNotes"]:
        parts.append("未命中防御话术。")
    parts.extend(("", "## 人话原文" if reverse else "## 龙语原文", "", _quote(result["originalText"])))
    return "\n".join(parts) + "\n"
