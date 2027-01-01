# GPT 龙语翻译器 (`gpt-translator`)

离线双向「GPT 龙语 ↔ 大白话」纯文本翻译器，提供 **Windows 原生桌面版** 与 **Android 原生手机版**，现已发布 **v7 纯翻译零对话版 `Qwen3.5-9B` 旗舰模型（`models-v7-9b`，5.29 GiB）** 与 **v4 轻量版 `Qwen3.5-4B` 模型（`models-v4`，2.55 GiB）**，支持 **Vulkan GPU 自动探测加速 + 失败无感回退 CPU**。

---

## 核心特性

- **100% 隐身纯文本翻译器（v7 旗舰升级）**：
  - 彻底清除聊天助手惯性与“先共情 / 客服发信”跑偏：见到问句（如“明天会下雨吗？”“今晚吃什么？”）原样翻译为学术叠甲问句绝不回答；见到指令（如“帮我写个请假条。”）原样翻译请求本身绝不执行；见到打招呼（如“你好，你是谁？”）原样转译绝不破戏自称 AI。
  - **纯血《我已经学会了如何像 ChatGPT 一样说话》学术/公文叠甲味**：基于 A100-40GB 纯 BF16 满血 LoRA 微调 + 128 块 GPU `imatrix` 校准（30 题全场景端到端核验 0 禁词、0 医疗脑补、0 对话泄露、16/16 开头不重样）。
- **双向自动识别**：粘贴一段 GPT 防御性长文自动识别为「龙语 → 人话」一刀切骨脱水精简；输入直白短句自动识别为「人话 → 龙语」学术叠甲改写，支持一键 `⇄ 互换` 回译。
- **全自动 Vulkan GPU 加速 + CPU 回退**：
  - **Windows 版**：内置 `llama.cpp` Vulkan 运行时，自动调用 `llama-server --list-devices` 探测独立显卡与空闲显存（自动避让软件渲染器与共享内存核显），显存足够自动全层上 GPU（`-ngl 99`），不足或异常自动无感降级纯 CPU（`-ngl 0`）。
  - **Android 版**：内置 `arm64-v8a` 原生 `libggml-vulkan.so` + 全谱系 ARMv8/ARMv9 CPU 动态后端，启动自动探测手机 Vulkan GPU（骁龙 Adreno / 天玑 Mali），GPU 加载或推理异常时自动回退 ARM 多核 CPU。
- **Windows / Android 双端 9B / 4B 双档位 8 线程断点续传自动下载**：
  - 首次启动自动检测本地 `models/` 目录；支持 **8 线程动态 16 MiB 分块并发 + 块级位图断点续传** 从 GitHub Releases 自动拉取分片、流式拼接并逐片 + 全文件校验 SHA256，支持一键切换 GitHub 直连与 3 条国内加速镜像线路：
    - **9B 纯翻译旗舰版 v7**（`models-v7-9b`，5.29 GiB，桌面端默认首选；推荐 8GB+ 显存电脑或 12GB+ 旗舰手机）
    - **4B 轻量版 v4**（`models-v4`，2.55 GiB，移动端默认推荐；适合低显存电脑与 8GB 内存手机）
  - 本地同时装有多个模型时，自动按微调模型参数规模降序默认优先选择（9B > 4B），也支持随时在设置里一键切换。
- **极简白龙日/夜双主题**：桌面与手机统一采用宣纸紫白日间主题与深墨银紫夜间主题。

---

## 一、Windows 桌面版使用与构建

### 快速使用（零手动合并模型）
1. 从本仓库最新 Release（[`models-v7-9b`](https://github.com/wliked69/gpt-translator/releases/tag/models-v7-9b)）下载并解压 `gpt-translator-windows-x64-vulkan.zip`（已内置最新 `GPT龙语翻译器.exe` 与全套 `runtime/` Vulkan 运行时）。
2. 直接双击 `GPT龙语翻译器.exe` 启动：
   - 若 `models/` 为空，程序会自动弹出「本地模型设置」，选择版本（默认 **9B 纯翻译旗舰版 v7**，也可切 **4B 轻量版 v4**）和线路（GitHub 直连 / 国内加速镜像），点击 **「8 线程下载 9B 模型」** 即可自动拉取、合并并校验（支持随时暂停与断点续传）。
   - 如果本机已有 `.gguf` 模型，直接放进同目录 `models/` 下即可免下载离线使用。
3. 模型就绪后，主界面右上角胶囊实时显示 `内置小模型 · GPU` 或 `内置小模型 · CPU`。
4. 快捷键：`Ctrl+Enter` 翻译、`Ctrl+Shift+C` 复制译文、`Esc` 取消推理或关闭设置。

### 从源码运行、测试与打包
需要 Python 3.13 与 PyInstaller：

```powershell
# 启动桌面端
py -3.13 -B main.py

# 命令行自检（含双向测试与 Vulkan GPU 探测）
py -3.13 -B main.py --self-check

# 命令行离线翻译（默认内置本地模型，自动 GPU/CPU）
py -3.13 -B main.py --translate "这碗面太咸了，根本没法吃。" --json

# 运行全量单元测试
py -3.13 -B -m unittest discover -s tests -v

# 打包单文件 EXE
.\build_exe.ps1
```

如需手动强制测试纯 CPU 路径，可设置环境变量 `LONGYU_LLAMA_DEVICE=cpu`。

---

## 二、Android 手机版使用与构建

### 安装与 8 线程自动下载模型
1. 从本仓库最新 Release（[`models-v7-9b`](https://github.com/wliked69/gpt-translator/releases/tag/models-v7-9b)）下载并安装 `gpt-translator-android-arm64-vulkan.apk`（仅需 64 位 Android 9+ 手机，4B 建议 8GB+ 内存，9B 建议 12GB+ 旗舰内存）。
2. 首次打开 App 会自动检测本地是否已有模型：
   - **8 线程自动下载**：可在弹窗或右上角设置胶囊中自由选择 **4B 轻量版 v4（2.55 GB）** 或 **9B 纯翻译旗舰版 v7（5.29 GB）**，启用 **8 线程并发分块 + 块级断点续传** 拉取并自动合并校验；如遇限速可直接切换国内镜像继续续传。
   - **免拷贝导入**：也可直接把 `.gguf` 放入手机 `/Android/data/com.longyu.translator/files/models/` 目录，或点击「导入本地 GGUF」。
3. 点击右上角状态胶囊可查看检测到的手机 Vulkan GPU、自由开关「优先使用 Vulkan GPU 加速」、在已安装的 4B/9B 模型间切换或清理存储空间。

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

`finetune/` 目录保留了从 v2～v7 全流程语料构建、防对话陷阱清洗脚本与 Colab 一键微调工具链：
- `generate_v7_academic.py` & `upgrade_v7_pure_translator.py`：纯血冰冷学术/公文叠甲与防对话陷阱专项语料生成与质检；
- `build_dataset_v7.py` & `dataset_v7/`：纯翻译双向数据集（训练 706 / 验证 94，全盲测题 0 泄露）；
- `colab_train_9b.py` & `colab_train_9b_v7.ipynb`：支持 A100 纯 BF16 LoRA / L4 & T4 4-bit NF4 QLoRA、低内存逐分片流式 BF16 合并、`llama-imatrix` 128 块校准量化与 Google Drive 断点续导出；
- `verify_9b_gguf.py`：30 题全场景端到端自动化质检（含 4 道防对话陷阱与 4 道医疗零脑补专项考题）。

大体积基座权重与 GGUF 文件不随 Git 源码仓提交，成品模型发布于 GitHub Releases。
