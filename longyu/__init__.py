"""GPT 龙语翻译器原生桌面核心。"""

from .engine import (DIRECTIONS, INTENSITIES, RESOLVED_DIRECTIONS, RESOLVED_STYLES, SCENES, SCENE_NAMES, STYLES,
                     analyze_and_translate, detect_scene, dragon_evidence, report_metrics, validate_custom_rules)
from .ai_providers import ProviderError, detect_codex_environment, translate_request, translate_with_codex, translate_with_llm
from .local_model import (LocalLlamaRuntime, detect_local_model_environment, get_local_model_runtime,
                          parse_llama_devices, probe_local_model_devices, select_gpu_device,
                          translate_with_local_model)
from .model_downloader import (DEFAULT_MANIFEST_URL, MIRROR_OPTIONS, DownloadCancelled, DownloadError,
                               download_file_parallel, download_model_from_github, fetch_remote_manifest)
from .patterns import CATEGORIES
from .prompts import build_system_prompt, build_user_prompt, parse_ai_translation_response
from .report import markdown_report

APP_VERSION = "1.0.0"
APP_NAME = "GPT 龙语翻译器"

__all__ = [
    "APP_VERSION", "APP_NAME", "CATEGORIES", "analyze_and_translate", "validate_custom_rules",
    "ProviderError", "detect_codex_environment", "translate_request", "translate_with_codex", "translate_with_llm",
    "DIRECTIONS", "RESOLVED_DIRECTIONS", "STYLES", "RESOLVED_STYLES", "INTENSITIES", "SCENES", "SCENE_NAMES",
    "detect_scene", "dragon_evidence", "report_metrics", "build_system_prompt", "build_user_prompt", "parse_ai_translation_response",
    "markdown_report", "detect_local_model_environment", "parse_llama_devices", "probe_local_model_devices",
    "select_gpu_device", "LocalLlamaRuntime", "get_local_model_runtime", "translate_with_local_model",
    "DEFAULT_MANIFEST_URL", "MIRROR_OPTIONS", "DownloadCancelled", "DownloadError",
    "download_file_parallel", "download_model_from_github", "fetch_remote_manifest",
]
