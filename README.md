# GPT 龙语翻译器 (`gpt-translator`)

离线双向「GPT 龙语 ↔ 大白话」翻译器，提供 **Windows 原生桌面版** 与 **Android 原生手机版**，基于微调后的 `Qwen3.5-4B`（`Q4_K_M` GGUF）本地推理，支持 **Vulkan GPU 自动探测加速 + 失败无感回退 CPU**。

---

## 核心特性

- **双向自动识别**：粘贴一段 GPT 防御性长文自动识别为「龙语 → 人话」脱水精简；输入直白短句自动识别为「人话 → 龙语」场景润色，并支持一键 `⇄ 互换` 回译。
- **全自动 Vulkan GPU 加速 + CPU 回退**：
  - **Windows 版**：内置 `llama.cpp` Vulkan 运行时，自动调用 `llama-server --list-devices` 探测独立显卡与空闲显存（自动避让软件渲染器与共享内存核显），显存足够自动全层上 GPU（`-ngl 99`），不足或异常自动无感降级纯 CPU（`-ngl 0`）。
  - **Android 版**：内置 `arm64-v8a` 原生 `libggml-vulkan.so` + 全谱系 ARMv8/ARMv9 CPU 动态后端，启动自动探测手机 Vulkan GPU（如骁龙 Adreno / 天玑 Mali），GPU 加载或推理异常时自动回退 ARM 多核 CPU。
- **手机端无模型自动识别与 GitHub 断点续传下载**：
  - 打开安卓版自动扫描本地模型目录；若尚未安装模型，自动弹出引导卡片，支持一键从本仓库 GitHub Releases（`models-v4`）分片断点续传下载、自动流式拼接并校验 SHA256（支持切换直连 / 镜像线路，也支持直接导入本地 `.gguf`）。
- **极简白龙日/夜双主题**：桌面与手机统一采用宣纸紫白日间主题与深墨银紫夜间主题。

---

## 一、Windows 桌面版使用与构建

### 快速使用
1. 将打包好的 `GPT龙语翻译器.exe`、Windows Vulkan 版 `llama.cpp`（放入 `runtime/`）与 `qwen3.5-4b-longyu-q4_k_m.gguf`（放入 `models/`）放在同一目录。
2. 双击 `GPT龙语翻译器.exe` 即可启动，主界面右上角胶囊会实时显示 `内置小模型 · GPU` 或 `内置小模型 · CPU`。
3. 快捷键：`Ctrl+Enter` 翻译、`Ctrl+Shift+C` 复制译文、`Esc` 取消推理或关闭设置。

### 从源码运行、测试与打包
需要 Python 3.13 与 PyInstaller：

```powershell
# 启动桌面端
py -3.13 -B main.py

# 命令行自检（含双向测试与 Vulkan GPU 探测）
py -3.13 -B main.py --self-check

# 命令行离线翻译（默认内置本地小模型，自动 GPU/CPU）
py -3.13 -B main.py --translate "这碗面太咸了，根本没法吃。" --json

# 运行全量单元测试
py -3.13 -B -m unittest discover -s tests -v

# 打包单文件 EXE
.\build_exe.ps1
```

如需手动强制测试纯 CPU 路径，可设置环境变量 `LONGYU_LLAMA_DEVICE=cpu`。

---

## 二、Android 手机版使用与构建

### 安装与自动下载模型
1. 从本仓库 Releases 下载并安装 `GPT龙语翻译器-android-arm64-vulkan.apk`（仅需 64 位 Android 9+ 手机，建议 8GB+ 运行内存）。
2. 首次打开 App 会自动检测本地是否已有模型：
   - **自动下载**：点击「从 GitHub 下载」即可从本仓库 `models-v4` Release 拉取 4B 模型分片并自动合并校验（支持暂停与断点续传，可在顶部胶囊设置里切换镜像加速线路）。
   - **免拷贝导入**：也可直接通过数据线把 `qwen3.5-4b-longyu-q4_k_m.gguf` 放入手机的 `/Android/data/com.longyu.translator/files/models/` 目录，或点击「导入本地 GGUF」。
3. 点击右上角状态胶囊可查看检测到的手机 Vulkan GPU、自由开关「优先使用 Vulkan GPU 加速」或管理已下载模型。

### 从源码构建 Android APK
需准备 Android SDK（API 35）、NDK 28.x、JDK 17/21、CMake、VS2022 BuildTools（用于宿主机编译 `vulkan-shaders-gen`）以及 `llama.cpp` 源码：

```powershell
# 1. 交叉编译 arm64-v8a llama.cpp（Vulkan GPU + ARM CPU 全特性变体）与 JNI 库
python -B android/scripts/build_native.py

# 2. 运行 Android Kotlin 单元测试并构建 APK
python -B android/scripts/build_apk.py
```

---

## 三、模型微调与数据集脚本（`finetune/`）

`finetune/` 目录保留了双师异构语料构建（`build_dataset_v2.py` ~ `build_dataset_v4.py`）、LoRA 微调脚本（`train_lora.py`）与 `llama-imatrix` 校准量化导出脚本（`export_gguf.py`）。大体积基座权重与 GGUF 文件不随 Git 源码仓提交，模型成品发布于 GitHub Releases。
