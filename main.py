"""GPT 龙语翻译器的桌面、命令行翻译和无窗口自检入口。"""

import argparse
import json
import os
import sys

from longyu import (APP_NAME, APP_VERSION, DIRECTIONS, INTENSITIES, STYLES, ProviderError,
                    detect_local_model_environment, storage, translate_request)


def _output(text, error=False):
    text += "\n"
    stream = sys.stderr if error else sys.stdout
    if stream is not None:
        if not stream.isatty() and hasattr(stream, "buffer"):
            stream.buffer.write(text.encode("utf-8"))
            stream.buffer.flush()
        else:
            stream.write(text)
            stream.flush()
        return
    if os.name != "nt":
        return
    # 无控制台的打包程序仍可向调用方重定向的原生管道输出 UTF-8。
    import ctypes
    from ctypes import wintypes
    kernel = ctypes.windll.kernel32
    kernel.GetStdHandle.argtypes = [wintypes.DWORD]
    kernel.GetStdHandle.restype = wintypes.HANDLE
    number = -12 if error else -11
    handle = kernel.GetStdHandle(number)
    if handle in (None, ctypes.c_void_p(-1).value):
        if not kernel.AttachConsole(wintypes.DWORD(-1)):
            return
        handle = kernel.GetStdHandle(number)
    handle = wintypes.HANDLE(handle)
    written, mode = wintypes.DWORD(), wintypes.DWORD()
    if kernel.GetConsoleMode(handle, ctypes.byref(mode)):
        for start in range(0, len(text), 8000):
            chunk = text[start:start + 8000]
            kernel.WriteConsoleW(handle, ctypes.c_wchar_p(chunk), len(chunk.encode("utf-16-le")) // 2,
                                 ctypes.byref(written), None)
    else:
        data = text.encode("utf-8")
        kernel.WriteFile(handle, data, len(data), ctypes.byref(written), None)


def self_check():
    source = "如果周五下雨，就把会议改到15点。"
    reverse = translate_request(source, direction="to_dragon", style="auto")
    dragon = reverse["translatedText"]
    forward = translate_request(dragon, direction="to_plain", style="auto")
    bidirectional = (reverse["metrics"]["expansionRatio"] > 0 and forward["translatedText"] == source
                     and all(r["highlights"] and all(dragon[h["start"]:h["end"]] == h["text"] for h in r["highlights"])
                             for r in (forward, reverse)))
    automatic = all((r["direction"], r["style"]) == expected for r, expected in (
        (translate_request(source, direction="auto", style="auto"), ("to_dragon", "tldr")),
        (translate_request(dragon, direction="auto", style="auto"), ("to_plain", "plain"))))
    return {"name": APP_NAME, "version": APP_VERSION, "localTestPassed": bidirectional and automatic,
            "bidirectionalTestPassed": bidirectional, "autoTestPassed": automatic,
            "localModel": detect_local_model_environment(probe_devices=True)}


def main(argv=None):
    parser = argparse.ArgumentParser(prog="GPT龙语翻译器", description="打开双向翻译工作台，或直接在终端翻译。", add_help=False)
    parser._optionals.title = "选项"
    parser.add_argument("-h", "--help", action="help", help="显示命令说明")
    actions = parser.add_mutually_exclusive_group()
    actions.add_argument("--self-check", action="store_true", help="输出双向自检和本地小模型 GPU/CPU 探测摘要")
    actions.add_argument("--translate", metavar="原文", help="翻译指定文字")
    parser.add_argument("--direction", choices=DIRECTIONS, default="auto", help="翻译方向")
    parser.add_argument("--style", choices=STYLES, default="auto", help="翻译风格")
    parser.add_argument("--aggressiveness", choices=INTENSITIES, default="standard", help="改写强度")
    parser.add_argument("--mode", choices=("local_model",), default="local_model", help="翻译引擎（仅内置本地小模型）")
    parser.add_argument("--json", action="store_true", help="输出完整 JSON 译稿")
    args = parser.parse_args(argv)
    if args.self_check:
        _output(json.dumps(self_check(), ensure_ascii=False, indent=2))
    elif args.translate is not None:
        try:
            settings = storage.load_settings(desktop=True) | {"direction": args.direction, "style": args.style,
                                                              "aggressiveness": args.aggressiveness}
            options = storage.translation_options(settings, storage.load_rules(), args.mode)
            result = translate_request(args.translate, **options)
        except (ProviderError, OSError) as exc:
            _output(str(exc), error=True)
            return 1
        _output(json.dumps(result, ensure_ascii=False, indent=2) if args.json else result["translatedText"])
    else:
        from longyu.gui import launch_gui
        launch_gui()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
