#include <android/log.h>
#include <jni.h>
#include <unistd.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstring>
#include <mutex>
#include <sstream>
#include <string>
#include <vector>

#include "chat.h"
#include "common.h"
#include "ggml-backend.h"
#include "llama.h"
#include "sampling.h"

#define LOG_TAG "LongyuJNI"
#define LOGI(...) __android_log_print(ANDROID_LOG_INFO, LOG_TAG, __VA_ARGS__)
#define LOGW(...) __android_log_print(ANDROID_LOG_WARN, LOG_TAG, __VA_ARGS__)
#define LOGE(...) __android_log_print(ANDROID_LOG_ERROR, LOG_TAG, __VA_ARGS__)

namespace {

constexpr int DEFAULT_N_CTX = 2048;
constexpr int BATCH_SIZE = 256;
constexpr int UBATCH_SIZE = 128;
constexpr size_t MIB = 1024ULL * 1024ULL;

struct EngineState {
    bool backend_initialized = false;
    llama_model * model = nullptr;
    llama_context * context = nullptr;
    common_chat_templates_ptr chat_templates;
    std::string loaded_path;
    std::string active_mode = "cpu";
    std::string active_device_id;
    std::string active_device_name = "CPU";
    int loaded_n_ctx = DEFAULT_N_CTX;
};

std::mutex g_mutex;
EngineState g_state;
std::atomic<bool> g_cancel{false};

void android_llama_log_cb(ggml_log_level level, const char * text, void *) {
    if (!text) return;
    int prio = ANDROID_LOG_DEBUG;
    if (level == GGML_LOG_LEVEL_ERROR) prio = ANDROID_LOG_ERROR;
    else if (level == GGML_LOG_LEVEL_WARN) prio = ANDROID_LOG_WARN;
    else if (level == GGML_LOG_LEVEL_INFO) prio = ANDROID_LOG_INFO;
    __android_log_print(prio, "LlamaCpp", "%s", text);
}

std::string json_escape(const std::string & input) {
    std::ostringstream out;
    out << '"';
    for (unsigned char c : input) {
        switch (c) {
            case '"':  out << "\\\""; break;
            case '\\': out << "\\\\"; break;
            case '\b': out << "\\b"; break;
            case '\f': out << "\\f"; break;
            case '\n': out << "\\n"; break;
            case '\r': out << "\\r"; break;
            case '\t': out << "\\t"; break;
            default:
                if (c < 0x20) {
                    char buf[8];
                    snprintf(buf, sizeof(buf), "\\u%04x", static_cast<unsigned int>(c));
                    out << buf;
                } else {
                    out << static_cast<char>(c);
                }
        }
    }
    out << '"';
    return out.str();
}

std::string to_lower(std::string s) {
    std::transform(s.begin(), s.end(), s.begin(), [](unsigned char c) {
        return static_cast<char>(std::tolower(c));
    });
    return s;
}

bool is_software_device(const std::string & id, const std::string & desc) {
    const std::string lid = to_lower(id);
    const std::string ldesc = to_lower(desc);
    if (lid.rfind("cpu", 0) == 0 || lid.rfind("rpc", 0) == 0) {
        return true;
    }
    return ldesc.find("llvmpipe") != std::string::npos ||
           ldesc.find("lavapipe") != std::string::npos ||
           ldesc.find("swiftshader") != std::string::npos ||
           ldesc.find("software") != std::string::npos ||
           ldesc.find("emulation") != std::string::npos;
}

std::string backend_prefix(const std::string & dev_id) {
    std::string out;
    for (unsigned char c : dev_id) {
        if (std::isalpha(c)) out.push_back(static_cast<char>(std::tolower(c)));
        else break;
    }
    return out.empty() ? "gpu" : out;
}

bool is_valid_utf8(const std::string & s) {
    const auto * bytes = reinterpret_cast<const unsigned char *>(s.data());
    size_t i = 0;
    const size_t n = s.size();
    while (i < n) {
        unsigned char b = bytes[i];
        size_t need = 0;
        if ((b & 0x80) == 0x00) need = 1;
        else if ((b & 0xE0) == 0xC0) need = 2;
        else if ((b & 0xF0) == 0xE0) need = 3;
        else if ((b & 0xF8) == 0xF0) need = 4;
        else return false;
        if (i + need > n) return false;
        for (size_t k = 1; k < need; ++k) {
            if ((bytes[i + k] & 0xC0) != 0x80) return false;
        }
        i += need;
    }
    return true;
}

void unload_locked() {
    g_state.chat_templates.reset();
    if (g_state.context) {
        llama_free(g_state.context);
        g_state.context = nullptr;
    }
    if (g_state.model) {
        llama_model_free(g_state.model);
        g_state.model = nullptr;
    }
    g_state.loaded_path.clear();
    g_state.active_mode = "cpu";
    g_state.active_device_id.clear();
    g_state.active_device_name = "CPU";
}

struct DeviceChoice {
    ggml_backend_dev_t handle = nullptr;
    std::string id;
    std::string name;
};

DeviceChoice find_gpu_device(const std::string & preferred_id) {
    DeviceChoice best;
    const std::string pref_lower = to_lower(preferred_id);
    const size_t count = ggml_backend_dev_count();
    for (size_t i = 0; i < count; ++i) {
        ggml_backend_dev_t dev = ggml_backend_dev_get(i);
        if (!dev) continue;
        const auto dtype = ggml_backend_dev_type(dev);
        if (dtype == GGML_BACKEND_DEVICE_TYPE_CPU) continue;
        const char * raw_id = ggml_backend_dev_name(dev);
        const char * raw_desc = ggml_backend_dev_description(dev);
        const std::string id = raw_id ? raw_id : "";
        const std::string desc = raw_desc ? raw_desc : id;
        if (is_software_device(id, desc)) continue;
        if (!pref_lower.empty() && to_lower(id) == pref_lower) {
            return {dev, id, desc};
        }
        if (best.handle == nullptr) {
            best = {dev, id, desc};
        }
    }
    return best;
}

bool try_load_locked(const std::string & path, int n_gpu_layers, ggml_backend_dev_t target_dev, int n_ctx) {
    unload_locked();

    llama_model_params mparams = llama_model_default_params();
    mparams.n_gpu_layers = n_gpu_layers;
    // Android 统一内存架构(UMA)：Vulkan GPU 卸载时禁用 mmap（LLAMA_LOAD_MODE_NONE），避免文件页 + GPU DMA-BUF 双份占用撑爆 12GB 手机触发 LMKD 闪退；
    // 纯 CPU 模式保留只读 mmap，避免额外匿名堆分配且便于内核按需回收文件页。
    mparams.load_mode = (n_gpu_layers > 0) ? LLAMA_LOAD_MODE_NONE : LLAMA_LOAD_MODE_MMAP;
    mparams.load_mtp = false;

    ggml_backend_dev_t dev_list[2] = {nullptr, nullptr};
    if (n_gpu_layers > 0 && target_dev != nullptr) {
        dev_list[0] = target_dev;
        dev_list[1] = nullptr;
        mparams.devices = dev_list;
    }

    LOGI("Loading model=%s ngl=%d ctx=%d", path.c_str(), n_gpu_layers, n_ctx);
    llama_model * model = llama_model_load_from_file(path.c_str(), mparams);
    if (!model) {
        LOGE("llama_model_load_from_file failed (ngl=%d)", n_gpu_layers);
        return false;
    }

    const int online_cores = static_cast<int>(sysconf(_SC_NPROCESSORS_ONLN));
    // 移动端 big.LITTLE 异构架构：decode 阶段限用大核（4 线程上限），避免小核拖慢屏障同步
    const int n_threads = online_cores >= 6 ? 4 : (online_cores >= 4 ? 3 : 2);
    const int n_threads_batch = std::max(n_threads, std::min(6, online_cores > 0 ? online_cores : 4));

    auto init_context = [&](llama_flash_attn_type fa_type, ggml_type kv_type) -> llama_context * {
        llama_context_params cparams = llama_context_default_params();
        cparams.n_ctx = static_cast<uint32_t>(std::max(1024, n_ctx));
        cparams.n_batch = BATCH_SIZE;
        cparams.n_ubatch = UBATCH_SIZE;
        cparams.n_seq_max = 1;
        cparams.n_rs_seq = 0;
        cparams.n_threads = n_threads;
        cparams.n_threads_batch = n_threads_batch;
        cparams.flash_attn_type = fa_type;
        cparams.type_k = kv_type;
        cparams.type_v = kv_type;
        cparams.offload_kqv = (n_gpu_layers > 0);
        return llama_init_from_model(model, cparams);
    };

    // 移动端 Qwen3.5 仅 1/4 层为注意力层，2048 上下文下 F16 KV 不足 16MB；
    // Vulkan 下避免强开 FA+Q8_0 造成驱动崩溃或着色器卡顿，长上下文(>2048)再启用 Q8_0 控显存。
    llama_context * ctx = nullptr;
    if (n_ctx > 2048) {
        ctx = init_context(LLAMA_FLASH_ATTN_TYPE_AUTO, GGML_TYPE_Q8_0);
    }
    if (!ctx) {
        ctx = init_context(LLAMA_FLASH_ATTN_TYPE_AUTO, GGML_TYPE_F16);
    }
    if (!ctx) {
        LOGW("AUTO+F16 KV context init failed (ngl=%d), falling back to FA_DISABLED+F16 KV", n_gpu_layers);
        ctx = init_context(LLAMA_FLASH_ATTN_TYPE_DISABLED, GGML_TYPE_F16);
    }
    if (!ctx) {
        LOGE("llama_init_from_model failed (ngl=%d)", n_gpu_layers);
        llama_model_free(model);
        return false;
    }

    g_state.model = model;
    g_state.context = ctx;
    g_state.chat_templates = common_chat_templates_init(model, "");
    g_state.loaded_path = path;
    g_state.loaded_n_ctx = n_ctx;
    return true;
}

std::string from_jstring(JNIEnv * env, jstring value) {
    if (!value) return "";
    const char * utf = env->GetStringUTFChars(value, nullptr);
    if (!utf) return "";
    std::string out(utf);
    env->ReleaseStringUTFChars(value, utf);
    return out;
}

// 将标准 UTF-8 安全转换为 UTF-16 jstring，规避 Android ART NewStringUTF 遇到 4 字节字符（如 Emoji）触发 SIGABRT 闪退
jstring to_jstring(JNIEnv * env, const std::string & utf8) {
    std::vector<jchar> utf16;
    utf16.reserve(utf8.size());
    const auto * s = reinterpret_cast<const unsigned char *>(utf8.data());
    const size_t n = utf8.size();
    size_t i = 0;
    while (i < n) {
        uint32_t cp = 0xFFFD;
        unsigned char b = s[i];
        if (b < 0x80) {
            cp = b;
            i += 1;
        } else if ((b & 0xE0) == 0xC0 && i + 1 < n && (s[i + 1] & 0xC0) == 0x80) {
            cp = ((b & 0x1F) << 6) | (s[i + 1] & 0x3F);
            i += 2;
        } else if ((b & 0xF0) == 0xE0 && i + 2 < n && (s[i + 1] & 0xC0) == 0x80 && (s[i + 2] & 0xC0) == 0x80) {
            cp = ((b & 0x0F) << 12) | ((s[i + 1] & 0x3F) << 6) | (s[i + 2] & 0x3F);
            i += 3;
        } else if ((b & 0xF8) == 0xF0 && i + 3 < n && (s[i + 1] & 0xC0) == 0x80 &&
                   (s[i + 2] & 0xC0) == 0x80 && (s[i + 3] & 0xC0) == 0x80) {
            cp = ((b & 0x07) << 18) | ((s[i + 1] & 0x3F) << 12) | ((s[i + 2] & 0x3F) << 6) | (s[i + 3] & 0x3F);
            i += 4;
        } else {
            i += 1;
        }
        if (cp <= 0xFFFF) {
            utf16.push_back(static_cast<jchar>(cp));
        } else if (cp <= 0x10FFFF) {
            cp -= 0x10000;
            utf16.push_back(static_cast<jchar>(0xD800 | (cp >> 10)));
            utf16.push_back(static_cast<jchar>(0xDC00 | (cp & 0x3FF)));
        } else {
            utf16.push_back(static_cast<jchar>(0xFFFD));
        }
    }
    return env->NewString(utf16.data(), static_cast<jsize>(utf16.size()));
}

}  // namespace

extern "C" {

JNIEXPORT jstring JNICALL
Java_com_longyu_translator_nativebridge_LlamaNativeBridge_nativeInit(
        JNIEnv * env, jobject, jstring jNativeLibDir) {
    std::lock_guard<std::mutex> lock(g_mutex);
    const std::string lib_dir = from_jstring(env, jNativeLibDir);
    if (!g_state.backend_initialized) {
        llama_log_set(android_llama_log_cb, nullptr);
        if (!lib_dir.empty()) {
            LOGI("Loading GGML backends from: %s", lib_dir.c_str());
            ggml_backend_load_all_from_path(lib_dir.c_str());
        } else {
            ggml_backend_load_all();
        }
        llama_backend_init();
        g_state.backend_initialized = true;
    }

    std::ostringstream backends;
    for (size_t i = 0; i < ggml_backend_reg_count(); ++i) {
        auto * reg = ggml_backend_reg_get(i);
        if (!reg) continue;
        if (i > 0) backends << ",";
        backends << ggml_backend_reg_name(reg);
    }
    LOGI("Loaded backends: %s", backends.str().c_str());
    return env->NewStringUTF(backends.str().c_str());
}

JNIEXPORT jstring JNICALL
Java_com_longyu_translator_nativebridge_LlamaNativeBridge_nativeProbeDevices(
        JNIEnv * env, jobject) {
    std::lock_guard<std::mutex> lock(g_mutex);
    std::ostringstream out;
    out << "[";
    bool first = true;
    const size_t count = ggml_backend_dev_count();
    for (size_t i = 0; i < count; ++i) {
        ggml_backend_dev_t dev = ggml_backend_dev_get(i);
        if (!dev) continue;
        const auto dtype = ggml_backend_dev_type(dev);
        if (dtype == GGML_BACKEND_DEVICE_TYPE_CPU) continue;

        const char * raw_id = ggml_backend_dev_name(dev);
        const char * raw_desc = ggml_backend_dev_description(dev);
        const std::string id = raw_id ? raw_id : "";
        const std::string desc = raw_desc ? raw_desc : id;
        size_t free_bytes = 0, total_bytes = 0;
        ggml_backend_dev_memory(dev, &free_bytes, &total_bytes);

        const char * type_str = "gpu";
        if (dtype == GGML_BACKEND_DEVICE_TYPE_IGPU) type_str = "igpu";
        else if (dtype == GGML_BACKEND_DEVICE_TYPE_ACCEL) type_str = "accel";

        if (!first) out << ",";
        first = false;
        out << "{"
            << "\"id\":" << json_escape(id) << ","
            << "\"backend\":" << json_escape(backend_prefix(id)) << ","
            << "\"name\":" << json_escape(desc) << ","
            << "\"type\":" << json_escape(type_str) << ","
            << "\"totalMiB\":" << (total_bytes / MIB) << ","
            << "\"freeMiB\":" << (free_bytes / MIB) << ","
            << "\"isSoftware\":" << (is_software_device(id, desc) ? "true" : "false")
            << "}";
    }
    out << "]";
    return env->NewStringUTF(out.str().c_str());
}

JNIEXPORT jstring JNICALL
Java_com_longyu_translator_nativebridge_LlamaNativeBridge_nativeLoadModel(
        JNIEnv * env, jobject, jstring jModelPath, jboolean jUseGpu, jstring jPreferredDevice, jint jNCtx) {
    std::lock_guard<std::mutex> lock(g_mutex);
    const std::string path = from_jstring(env, jModelPath);
    const std::string pref = from_jstring(env, jPreferredDevice);
    const bool want_gpu = (jUseGpu == JNI_TRUE);
    const int n_ctx = jNCtx > 0 ? static_cast<int>(jNCtx) : DEFAULT_N_CTX;

    if (path.empty()) {
        return env->NewStringUTF("{\"ok\":false,\"error\":\"模型路径为空\"}");
    }

    const DeviceChoice gpu = want_gpu ? find_gpu_device(pref) : DeviceChoice{};
    const std::string target_mode = (want_gpu && gpu.handle != nullptr) ? "gpu" : "cpu";

    // 已加载相同模型且加速模式一致时直接复用
    if (g_state.model != nullptr && g_state.context != nullptr &&
        g_state.loaded_path == path && g_state.loaded_n_ctx == n_ctx &&
        g_state.active_mode == target_mode &&
        (target_mode == "cpu" || g_state.active_device_id == gpu.id)) {
        std::ostringstream ok;
        ok << "{\"ok\":true,\"reused\":true,\"acceleration\":" << json_escape(g_state.active_mode)
           << ",\"device\":" << json_escape(g_state.active_device_id)
           << ",\"deviceName\":" << json_escape(g_state.active_device_name)
           << ",\"fallback\":false,\"error\":\"\"}";
        return env->NewStringUTF(ok.str().c_str());
    }

    if (want_gpu && gpu.handle != nullptr) {
        if (try_load_locked(path, 99, gpu.handle, n_ctx)) {
            g_state.active_mode = "gpu";
            g_state.active_device_id = gpu.id;
            g_state.active_device_name = gpu.name;
            std::ostringstream ok;
            ok << "{\"ok\":true,\"reused\":false,\"acceleration\":\"gpu\""
               << ",\"device\":" << json_escape(gpu.id)
               << ",\"deviceName\":" << json_escape(gpu.name)
               << ",\"fallback\":false,\"error\":\"\"}";
            return env->NewStringUTF(ok.str().c_str());
        }
        LOGW("Vulkan GPU load failed on %s, automatically falling back to CPU", gpu.name.c_str());
        if (try_load_locked(path, 0, nullptr, n_ctx)) {
            g_state.active_mode = "cpu";
            g_state.active_device_id.clear();
            g_state.active_device_name = "CPU";
            return env->NewStringUTF(
                "{\"ok\":true,\"reused\":false,\"acceleration\":\"cpu\",\"device\":\"\","
                "\"deviceName\":\"CPU\",\"fallback\":true,"
                "\"fallbackReason\":\"Vulkan GPU 加载失败，已自动回退 CPU\",\"error\":\"\"}"
            );
        }
        return env->NewStringUTF(
            "{\"ok\":false,\"error\":\"GPU 与 CPU 均无法加载该 GGUF 模型，请检查文件完整性或手机可用内存。\"}"
        );
    }

    if (try_load_locked(path, 0, nullptr, n_ctx)) {
        g_state.active_mode = "cpu";
        g_state.active_device_id.clear();
        g_state.active_device_name = "CPU";
        return env->NewStringUTF(
            "{\"ok\":true,\"reused\":false,\"acceleration\":\"cpu\",\"device\":\"\","
            "\"deviceName\":\"CPU\",\"fallback\":false,\"error\":\"\"}"
        );
    }
    return env->NewStringUTF(
        "{\"ok\":false,\"error\":\"模型加载失败，请检查 GGUF 文件是否完整以及手机剩余内存是否足够。\"}"
    );
}

JNIEXPORT jstring JNICALL
Java_com_longyu_translator_nativebridge_LlamaNativeBridge_nativeGenerate(
        JNIEnv * env, jobject,
        jstring jSystemPrompt, jstring jUserPrompt,
        jint jMaxTokens, jfloat jTemperature, jint jSeed, jfloat jPresencePenalty, jobject jCallback) {
    std::lock_guard<std::mutex> lock(g_mutex);
    if (!g_state.model || !g_state.context) {
        return env->NewStringUTF("{\"ok\":false,\"error\":\"尚未加载本地模型\"}");
    }

    g_cancel.store(false);
    const std::string sys_prompt = from_jstring(env, jSystemPrompt);
    const std::string user_prompt = from_jstring(env, jUserPrompt);
    const int max_tokens = std::max(16, std::min(1536, static_cast<int>(jMaxTokens)));
    const float temperature = jTemperature > 0.0f ? static_cast<float>(jTemperature) : 0.25f;

    jmethodID on_token_method = nullptr;
    if (jCallback != nullptr) {
        jclass cb_cls = env->GetObjectClass(jCallback);
        if (cb_cls != nullptr) {
            on_token_method = env->GetMethodID(cb_cls, "onToken", "(Ljava/lang/String;)V");
            env->DeleteLocalRef(cb_cls);
        }
    }

    // 每次翻译清空 KV 缓存，彻底无状态
    llama_memory_clear(llama_get_memory(g_state.context), false);

    // 严格复用 Qwen3.5 聊天模板且关闭 thinking，与桌面版字节级对齐
    std::string formatted_prompt;
    if (g_state.chat_templates) {
        common_chat_templates_inputs inputs;
        common_chat_msg m_sys;
        m_sys.role = "system";
        m_sys.content = sys_prompt;
        common_chat_msg m_usr;
        m_usr.role = "user";
        m_usr.content = user_prompt;
        inputs.messages = {m_sys, m_usr};
        inputs.add_generation_prompt = true;
        inputs.use_jinja = true;
        inputs.enable_thinking = false;
        inputs.reasoning_format = COMMON_REASONING_FORMAT_NONE;
        try {
            const auto params = common_chat_templates_apply(g_state.chat_templates.get(), inputs);
            formatted_prompt = params.prompt.str();
        } catch (const std::exception & e) {
            LOGW("Jinja chat template apply failed (%s), falling back to ChatML", e.what());
        }
    }
    if (formatted_prompt.empty()) {
        formatted_prompt =
            "<|im_start|>system\n" + sys_prompt + "<|im_end|>\n"
            "<|im_start|>user\n" + user_prompt + "<|im_end|>\n"
            "<|im_start|>assistant\n<think>\n\n</think>\n\n";
    }

    auto tokens = common_tokenize(g_state.context, formatted_prompt, true, true);
    const int n_ctx = static_cast<int>(llama_n_ctx(g_state.context));
    const int max_prompt = std::max(128, n_ctx - max_tokens - 16);
    if (static_cast<int>(tokens.size()) > max_prompt) {
        tokens.resize(static_cast<size_t>(max_prompt));
    }

    common_params_sampling sparams;
    sparams.temp = temperature;
    sparams.top_p = 0.90f;
    sparams.top_k = 40;
    sparams.min_p = 0.05f;
    if (jSeed >= 0) {
        sparams.seed = static_cast<uint32_t>(jSeed);
    }
    if (jPresencePenalty > 0.0f) {
        sparams.penalty_present = static_cast<float>(jPresencePenalty);
    }
    common_sampler * sampler = common_sampler_init(g_state.model, sparams);
    if (!sampler) {
        return env->NewStringUTF("{\"ok\":false,\"error\":\"初始化采样器失败\"}");
    }

    const auto t_start = std::chrono::steady_clock::now();
    common_batch batch(g_state.context);

    // 1. Prefill
    const int prompt_count = static_cast<int>(tokens.size());
    for (int i = 0; i < prompt_count; i += BATCH_SIZE) {
        if (g_cancel.load()) {
            common_sampler_free(sampler);
            return env->NewStringUTF("{\"ok\":false,\"cancelled\":true,\"error\":\"已取消翻译\"}");
        }
        const int cur = std::min(BATCH_SIZE, prompt_count - i);
        batch.clear();
        for (int j = 0; j < cur; ++j) {
            const bool want_logit = (i + j == prompt_count - 1);
            batch.add(tokens[i + j], i + j, 0, want_logit);
        }
        if (llama_process(g_state.context, LLAMA_PROCESS_TYPE_DECODE, batch.get()) != 0) {
            common_sampler_free(sampler);
            return env->NewStringUTF("{\"ok\":false,\"decodeError\":true,\"error\":\"推理编码阶段出错\"}");
        }
    }

    const auto t_after_prompt = std::chrono::steady_clock::now();

    // 2. Decode loop
    const llama_vocab * vocab = llama_model_get_vocab(g_state.model);
    std::string pending_utf8;
    std::string full_output;
    int generated = 0;
    int cur_pos = prompt_count;

    for (int step = 0; step < max_tokens; ++step) {
        if (g_cancel.load()) {
            common_sampler_free(sampler);
            return env->NewStringUTF("{\"ok\":false,\"cancelled\":true,\"error\":\"已取消翻译\"}");
        }
        if (cur_pos >= n_ctx - 4) {
            break;
        }
        const llama_token next_tok = common_sampler_sample(sampler, g_state.context, -1);
        common_sampler_accept(sampler, next_tok, true);
        if (llama_vocab_is_eog(vocab, next_tok)) {
            break;
        }
        generated++;

        const std::string piece = common_token_to_piece(g_state.context, next_tok);
        pending_utf8 += piece;
        if (is_valid_utf8(pending_utf8)) {
            full_output += pending_utf8;
            if (jCallback != nullptr && on_token_method != nullptr && !pending_utf8.empty()) {
                jstring jPiece = to_jstring(env, pending_utf8);
                if (jPiece != nullptr) {
                    env->CallVoidMethod(jCallback, on_token_method, jPiece);
                    env->DeleteLocalRef(jPiece);
                }
            }
            pending_utf8.clear();
        }

        batch.clear();
        batch.add(next_tok, cur_pos, 0, true);
        if (llama_process(g_state.context, LLAMA_PROCESS_TYPE_DECODE, batch.get()) != 0) {
            common_sampler_free(sampler);
            return env->NewStringUTF("{\"ok\":false,\"decodeError\":true,\"error\":\"推理生成阶段出错\"}");
        }
        cur_pos++;
    }

    if (!pending_utf8.empty() && is_valid_utf8(pending_utf8)) {
        full_output += pending_utf8;
    }

    common_sampler_free(sampler);
    const auto t_end = std::chrono::steady_clock::now();

    const double prompt_ms = std::chrono::duration<double, std::milli>(t_after_prompt - t_start).count();
    const double gen_ms = std::chrono::duration<double, std::milli>(t_end - t_after_prompt).count();
    const double total_ms = std::chrono::duration<double, std::milli>(t_end - t_start).count();
    const double prompt_tps = prompt_ms > 0.1 ? (prompt_count * 1000.0 / prompt_ms) : 0.0;
    const double gen_tps = gen_ms > 0.1 ? (generated * 1000.0 / gen_ms) : 0.0;

    std::ostringstream res;
    res.setf(std::ios::fixed);
    res.precision(1);
    res << "{\"ok\":true"
        << ",\"text\":" << json_escape(full_output)
        << ",\"acceleration\":" << json_escape(g_state.active_mode)
        << ",\"device\":" << json_escape(g_state.active_device_id)
        << ",\"deviceName\":" << json_escape(g_state.active_device_name)
        << ",\"promptTokens\":" << prompt_count
        << ",\"generatedTokens\":" << generated
        << ",\"durationMs\":" << static_cast<long long>(std::llround(total_ms))
        << ",\"promptTps\":" << prompt_tps
        << ",\"genTps\":" << gen_tps
        << "}";
    return to_jstring(env, res.str());
}

JNIEXPORT void JNICALL
Java_com_longyu_translator_nativebridge_LlamaNativeBridge_nativeCancel(JNIEnv *, jobject) {
    g_cancel.store(true);
}

JNIEXPORT void JNICALL
Java_com_longyu_translator_nativebridge_LlamaNativeBridge_nativeUnload(JNIEnv *, jobject) {
    g_cancel.store(true);
    std::lock_guard<std::mutex> lock(g_mutex);
    unload_locked();
}

}  // extern "C"
