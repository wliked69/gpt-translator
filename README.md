# GPT 龙语翻译器 (`gpt-translator`)

离线双向「GPT 龙语 ↔ 大白话」纯文本翻译器，提供 **Windows 原生桌面版** 与 **Android 原生手机版**，现已发布 **v8 双向往返闭环双模型**：**`Qwen3.5-9B` 旗舰版（`models-v8-9b`，5.29 GiB）** 与 **`Qwen3.5-4B` 轻量版（`models-v8-4b`，2.55 GiB）**，支持 **CUDA / ROCm 自动检测 + 无感退回 Vulkan / CPU + 设置界面自由选择计算设备**。

---

## 核心特性

- **v8 双向往返闭环 + 100% 隐身纯文本翻译器**：
  - **高保真双向往返**：把「人话 → 龙语」生成的 200～350 字学术套娃长文直接发回「龙语 → 人话」，可完整剥净学术叠甲并高保真还原原意、人称、句型、情绪、数字与硬条件（41 题端到端验收含 10 题真·人→龙→人闭环全 PASS，0 禁词、0 幻觉、0 对话泄露、0 龙语残留）。
  - **纯血学术/公文叠甲味 & 零对话陷阱**：见到问句（如“明天会下雨吗？”）原样翻译为学术叠甲问句绝不回答；见到指令（如“帮我写个请假条。”）原样翻译请求本身绝不执行；见到打招呼原样转译绝不破戏自称 AI。
  - **主界面浓度切换 + 换个说法 + 实时流式逐字上屏**：双端主界面直接支持 `轻度 / 标准 / 满级` 三档浓度切换、`换个说法` 多样性重译、SSE 实时流式吐字与实时 `t/s` 速度显示。
- **CUDA / ROCm 自动检测 → Vulkan → CPU 逐级回退与设备自选**：
  - **Windows 版**：优先探测 **CUDA（NVIDIA）** 与 **ROCm（AMD，支持一键下载免 SDK 自包含 `gfx120X / gfx110X / gfx103X` 官方运行时，RX 9070 XT 实测 9B 可达 ~94 t/s）**，检测不到自动退回 **Vulkan**，显存不足自动启用部分层卸载或最终回退 **CPU**；支持在设置弹窗自由选择具体计算设备，热模型复用时 0ms 跳过重复设备探测，空闲 15 分钟自动释放显存。
  - **Android 版**：内置 `arm64-v8a` 原生 `libggml-vulkan.so` + 全谱系 ARMv8/ARMv9 CPU 动态后端与 big.LITTLE 大核线程绑定，支持 Flash Attention + Q8_0 KV Cache、系统划词/分享直达翻译与 9B 内存护栏。
- **Windows / Android 双端 9B / 4B 双档位 8 线程断点续传自动下载**：
  - 支持 **8 线程动态 16 MiB 分块并发 + 块级位图断点续传** 从 GitHub Releases 拉取分片、流式拼接并逐片 + 全文件校验 SHA256，支持 GitHub 直连与 3 条国内加速镜像线路：
    - **9B 双向闭环旗舰版 v8**（`models-v8-9b`，5.29 GiB，桌面端默认首选；推荐 8GB+ 显存电脑或 12GB+ 旗舰手机）
    - **4B 双向闭环轻量版 v8**（`models-v8-4b`，2.55 GiB，移动端默认推荐；适合低显存电脑与 8GB 内存手机）
- **极简白龙日/夜双主题**：桌面与手机统一采用宣纸紫白日间主题与深墨银紫夜间主题。

---

## 一、Windows 桌面版使用与构建

### 快速使用（零手动合并模型）
1. 从本仓库最新 Release（[`models-v8-9b`](https://github.com/wliked69/gpt-translator/releases/tag/models-v8-9b)）下载并解压 `gpt-translator-windows-x64-vulkan.zip`（或直接替换新版 `GPT龙语翻译器.exe`）。
2. 双击 `GPT龙语翻译器.exe` 启动：
   - 若 `models/` 为空，程序自动弹出「本地模型设置」，选择版本（默认 **9B 双向闭环旗舰版 v8**，也可切 **4B 双向闭环轻量版 v8**）与线路，点击 **「8 线程下载模型」** 自动拉取、合并并校验。
   - NVIDIA / AMD 独显用户可在「本地模型设置」中点击一键 8 线程下载对应 **CUDA / ROCm 加速运行时**，并在「计算设备」下拉框自由切换 `自动优选 / ROCm / CUDA / Vulkan / 纯 CPU`。
3. 快捷键：`Ctrl+Enter` 翻译、`Ctrl+Shift+C` 复制译文、`Esc` 取消推理或关闭设置。

### 从源码运行、测试与打包
需要 Python 3.13 与 PyInstaller：

```powershell
# 启动桌面端
py -3.13 -B main.py

# 命令行自检（含双向测试与 GPU 探测）
py -3.13 -B main.py --self-check

# 命令行离线翻译（默认内置本地模型，自动 GPU/CPU）
py -3.13 -B main.py --translate "这碗面太咸了，根本没法吃。" --json

# 运行全量单元测试
py -3.13 -B -m unittest discover -s tests -v

# 打包单文件 EXE
.\build_exe.ps1
```

---

## 二、Android 手机版使用与构建

### 安装与 8 线程自动下载模型
1. 从本仓库最新 Release（[`models-v8-9b`](https://github.com/wliked69/gpt-translator/releases/tag/models-v8-9b)）下载并安装 `GPT龙语翻译器-android-arm64-vulkan.apk`（仅需 64 位 Android 9+ 手机，4B 建议 8GB+ 内存，9B 建议 12GB+ 旗舰内存）。
2. 首次打开 App 自动检测本地模型：
   - **8 线程自动下载**：自由选择 **4B 双向闭环轻量版 v8（2.55 GB）** 或 **9B 双向闭环旗舰版 v8（5.29 GB）**，支持断点续传与国内镜像切换。
   - **系统划词 / 分享直达**：在任意 App 选中文字点「龙语翻译」或通过系统分享直接转入翻译。
   - **免拷贝导入**：也可直接把 `.gguf` 放入手机 `/Android/data/com.longyu.translator/files/models/` 目录，或点击「导入本地 GGUF」。

### 从源码构建 Android APK
需准备 Android SDK（API 35）、NDK 28.x、JDK 17/21、CMake、VS2022 BuildTools 以及 `llama.cpp` 源码：

```powershell
# 1. 交叉编译 arm64-v8a llama.cpp（Vulkan GPU + ARM CPU 全特性变体）与 JNI 库
python -B android/scripts/build_native.py

# 2. 运行 Android Kotlin 单元测试并构建 APK
python -B android/scripts/build_apk.py
```

---

## 三、模型微调与数据集脚本（`finetune/`）

`finetune/` 目录保留了从 v2～v8 全流程语料构建、双向往返闭环清洗脚本与 Colab 一键微调工具链：
- `generate_v8_roundtrip.py`：120 条高保真「人→龙→人」往返闭环与长段中英防丢细节语料生成与自动化质检；
- `build_dataset_v8.py` & `dataset_v8/`：双向往返闭环数据集（训练 1,073 / 验证 130，100% 全量 V7+V8 学术龙语正反双训）；
- `colab_train_9b.py` & `colab_train_v8.ipynb`：通用支持 `Qwen3.5-9B` 与 `Qwen3.5-4B` 纯 BF16 LoRA 精调、逐分片流式 BF16 合并、128 块 GPU `imatrix` 校准量化、GitHub Release 分片切分与 Google Drive 自动备份；
- `verify_9b_gguf.py`：41 题全场景端到端自动化质检（含 16 题人转龙、4 题医疗零脑补、4 题满级套娃、4 题防对话陷阱、3 题长段龙转人、10 题真·人→龙→人往返闭环专项验收）。

大体积基座权重与 GGUF 文件不随 Git 源码仓提交，成品模型发布于 GitHub Releases。
