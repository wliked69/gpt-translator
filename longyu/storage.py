"""桌面设置、用户词典和最近译稿的本地持久化。"""

from contextlib import contextmanager
import json
import os
from pathlib import Path
import tempfile
import threading
import time
from uuid import uuid4

from .ai_providers import ALLOWED_EFFORTS, DEFAULT_MODEL
from .engine import DIRECTIONS, INTENSITIES, STYLES

if os.name == "nt":
    import msvcrt
else:
    import fcntl


DEFAULT_SETTINGS = {
    "theme": "day", "auto_translate": True,
    "direction": "to_plain", "style": "plain", "aggressiveness": "standard", "mode": "local",
    "local_model_path": "", "local_model_timeout_sec": 120, "idle_unload_minutes": 15,
    "compute_device": "auto",
    # 推荐模型由引擎统一维护，已保存的模型选择在读取设置时优先。
    "codex_model": DEFAULT_MODEL, "codex_effort": "medium", "codex_timeout_sec": 120,
    "fallback_to_local": True, "base_url": "", "api_key": "", "model": "",
}
DESKTOP_DEFAULTS = DEFAULT_SETTINGS | {
    "direction": "auto", "style": "auto", "mode": "local_model", "fallback_to_local": False, "codex_effort": "max",
}
_CHOICES = {"theme": ("day", "night"), "direction": DIRECTIONS, "style": STYLES, "aggressiveness": INTENSITIES,
            "mode": ("local", "local_model", "codex", "llm"), "codex_effort": ALLOWED_EFFORTS}
_LOCK = threading.Lock()
_LIMIT = 20


def _directory(data_dir):
    if data_dir is not None:
        return Path(data_dir)
    if os.environ.get("APPDATA"):
        return Path(os.environ["APPDATA"], "GptLongyuTranslator")
    return Path.home() / ".gpt-longyu-translator"


@contextmanager
def _transaction(directory):
    # 文件锁独立于被替换的 JSON，两个桌面实例同时追加历史时也能看到对方的写入。
    with _LOCK:
        try:
            directory.mkdir(parents=True, exist_ok=True)
            with (directory / ".storage.lock").open("a+b") as handle:
                handle.seek(0)
                if os.name == "nt":
                    msvcrt.locking(handle.fileno(), msvcrt.LK_LOCK, 1)
                else:
                    fcntl.flock(handle.fileno(), fcntl.LOCK_EX)
                try:
                    yield
                finally:
                    if os.name == "nt":
                        handle.seek(0)
                        msvcrt.locking(handle.fileno(), msvcrt.LK_UNLCK, 1)
                    else:
                        fcntl.flock(handle.fileno(), fcntl.LOCK_UN)
        except OSError:
            raise OSError("无法访问本地数据，请检查数据目录的权限和可用空间。") from None


def _read(path, default):
    try:
        with path.open(encoding="utf-8-sig") as stream:
            return json.load(stream)
    except (FileNotFoundError, ValueError, RecursionError):
        return default


def _load(name, default, data_dir):
    path = _directory(data_dir) / name
    if not path.parent.exists():
        return default
    with _transaction(path.parent):
        return _read(path, default)


def _write(path, value):
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", errors="backslashreplace", newline="\n",
                                         prefix="." + path.name + ".", suffix=".tmp", dir=path.parent,
                                         delete=False) as stream:
            temporary = Path(stream.name)
            json.dump(value, stream, ensure_ascii=False, indent=2, allow_nan=False)
            stream.write("\n")
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
    except (TypeError, ValueError, RecursionError):
        raise ValueError("本地数据含有无法保存为 JSON 的值。") from None
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def _settings(value, desktop=False):
    settings = (DESKTOP_DEFAULTS if desktop else DEFAULT_SETTINGS).copy()
    if not isinstance(value, dict):
        return settings
    for key, default in DEFAULT_SETTINGS.items():
        item = value.get(key, settings[key])
        if key in _CHOICES:
            valid = item in _CHOICES[key]
        elif key in ("codex_timeout_sec", "local_model_timeout_sec"):
            valid = type(item) in (int, float) and 0 < item <= 2_147_483.647
        elif key == "idle_unload_minutes":
            valid = type(item) is int and 0 <= item <= 240
        elif key == "compute_device":
            valid = isinstance(item, str) and 0 < len(item.strip()) <= 128
            if valid:
                item = item.strip()
        else:
            valid = isinstance(item, type(default))
        if valid:
            settings[key] = item
    if desktop:
        settings["mode"] = "local_model"
        settings["fallback_to_local"] = False
    return settings


def load_settings(data_dir=None, *, desktop=False):
    return _settings(_load("settings.json", {}, data_dir), desktop)


def save_settings(settings, data_dir=None, *, desktop=False):
    """合并传入的设置项，未指定的项沿用已保存的值。"""
    if not isinstance(settings, dict):
        raise ValueError("设置须为字典。")
    path = _directory(data_dir) / "settings.json"
    with _transaction(path.parent):
        value = _settings(_settings(_read(path, {}), desktop) | settings, desktop)
        _write(path, value)
    return value


def translation_options(settings, rules, mode):
    """桌面和命令行共用同一组引擎参数，旧词典中没有启停标识的规则默认启用。"""
    return {
        "direction": settings.get("direction", "to_plain"), "style": settings["style"],
        "aggressiveness": settings["aggressiveness"], "mode": mode,
        "custom_rules": [rule for rule in rules if rule.get("enabled", True)],
        "codex_options": {"model": settings["codex_model"], "effort": settings["codex_effort"],
                          "timeout_sec": settings["codex_timeout_sec"]},
        "llm_options": {key: settings[key] for key in ("base_url", "api_key", "model")},
        "local_model_options": {"model_path": settings.get("local_model_path", ""),
                                "timeout_sec": settings.get("local_model_timeout_sec", 120),
                                "compute_device": settings.get("compute_device", "auto")},
        "fallback_to_local": settings["fallback_to_local"],
    }


def load_rules(data_dir=None):
    entries = _load("rules.json", [], data_dir)
    if not isinstance(entries, list):
        return []
    return [r for r in entries if isinstance(r, dict) and isinstance(r.get("pattern"), str)]


def save_rules(rules, data_dir=None):
    if not isinstance(rules, list) or not all(isinstance(r, dict) and isinstance(r.get("pattern"), str) for r in rules):
        raise ValueError("词典须为包含匹配词的规则列表。")
    path = _directory(data_dir) / "rules.json"
    with _transaction(path.parent):
        _write(path, rules)


def _identity(entry):
    if not isinstance(entry, dict):
        return None
    draft = entry.get("result", entry)
    if not isinstance(draft, dict) or not all(isinstance(draft.get(k), str) for k in ("originalText", "translatedText")):
        return None
    mode = draft.get("engine", "local")
    if isinstance(meta := draft.get("meta"), dict):
        mode = meta.get("requestedProvider", meta.get("provider", mode))
    mode = entry.get("mode", "llm" if mode == "openai-compatible" else mode)
    return (mode, draft["originalText"], draft.get("direction", "to_plain"), draft.get("style", "plain"), draft.get("aggressiveness", "standard"),
            draft["translatedText"])


def _history(value):
    if not isinstance(value, list):
        return []
    return [e for e in value if _identity(e) is not None][:_LIMIT]


def load_history(data_dir=None):
    return _history(_load("history.json", [], data_dir))


def append_history(entry, data_dir=None):
    """保存完整译稿或含 mode、result 的历史项，返回带编号和毫秒时间戳的记录。"""
    identity = _identity(entry)
    if identity is None:
        raise ValueError("历史记录须包含原文和完整译文。")
    path = _directory(data_dir) / "history.json"
    with _transaction(path.parent):
        entries = _history(_read(path, []))
        newest = entries[0] if entries else {}
        previous_time = newest.get("timestamp", newest.get("time", 0))
        timestamp = time.time_ns() // 1_000_000
        if type(previous_time) is int:
            timestamp = max(timestamp, previous_time + 1)
        entry_id = entry.get("id")
        duplicate = _identity(newest) == identity
        if duplicate:
            entry_id = entries.pop(0).get("id")
        if type(entry_id) not in (str, int) or any(e.get("id") == entry_id for e in entries):
            entry_id = uuid4().hex
        saved = dict(entry, id=entry_id, timestamp=timestamp)
        if "time" in entry or (duplicate and "time" in newest):
            saved["time"] = timestamp
        _write(path, [saved, *entries[:_LIMIT - 1]])
    return saved


def delete_history(entry_id, data_dir=None):
    path = _directory(data_dir) / "history.json"
    with _transaction(path.parent):
        entries = _history(_read(path, []))
        kept = [e for e in entries if e.get("id") != entry_id]
        if len(kept) != len(entries):
            _write(path, kept)


def clear_history(data_dir=None):
    path = _directory(data_dir) / "history.json"
    with _transaction(path.parent):
        _write(path, [])
