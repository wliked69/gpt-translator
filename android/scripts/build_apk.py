"""运行 Android 单元测试并构建 arm64-v8a（Vulkan GPU + ARM CPU）APK。"""

import os
from pathlib import Path
import shutil
import subprocess
import sys
import zipfile

ROOT = Path(__file__).resolve().parents[2]
JBR_HOME = Path(os.environ.get("JAVA_HOME", r"C:\Program Files\Android\Android Studio\jbr"))
DEFAULT_SDK = Path.home() / "AppData" / "Local" / "Android" / "Sdk"
ANDROID_SDK = Path(os.environ.get("ANDROID_HOME") or os.environ.get("ANDROID_SDK_ROOT") or str(DEFAULT_SDK))


def pick_drive():
    for letter in "MNOPQRSTUVWX":
        if not Path(f"{letter}:\\").exists():
            return f"{letter}:"
    raise RuntimeError("没有可用虚拟盘符")


def main():
    jnilibs = ROOT / "android" / "app" / "src" / "main" / "jniLibs" / "arm64-v8a"
    if not (jnilibs / "liblongyu_jni.so").is_file() or not (jnilibs / "libggml-vulkan.so").is_file():
        raise SystemExit(f"请先运行 android/scripts/build_native.py 编译原生库：{jnilibs}")

    drive = pick_drive()
    subprocess.run(["subst", drive, str(ROOT)], check=True)
    try:
        m_root = Path(drive + "\\")
        m_android = m_root / "android"
        gradle_home = m_root / "finetune" / ".cache" / "gradle"
        gradle_home.mkdir(parents=True, exist_ok=True)

        # 生成临时 local.properties（已由 .gitignore 忽略）
        local_props = m_android / "local.properties"
        sdk_escaped = str(ANDROID_SDK).replace("\\", "\\\\").replace(":", "\\:")
        local_props.write_text(f"sdk.dir={sdk_escaped}\n", encoding="utf-8")

        env = os.environ.copy()
        env["JAVA_HOME"] = str(JBR_HOME)
        env["ANDROID_HOME"] = str(ANDROID_SDK)
        env["ANDROID_SDK_ROOT"] = str(ANDROID_SDK)
        env["GRADLE_USER_HOME"] = str(gradle_home)
        env["PATH"] = f"{JBR_HOME / 'bin'};{env.get('PATH', '')}"

        tasks = ["testReleaseUnitTest", "assembleRelease", "--no-daemon"]
        cmd = ["cmd.exe", "/c", str(m_android / "gradlew.bat"), *tasks]
        subprocess.run(cmd, cwd=str(m_android), env=env, check=True)

        built_apk = m_android / "app" / "build" / "outputs" / "apk" / "release" / "app-release.apk"
        if not built_apk.is_file():
            raise SystemExit(f"未找到编译产物：{built_apk}")

        out_apk = ROOT / "GPT龙语翻译器-android-arm64-vulkan.apk"
        shutil.copy2(built_apk, out_apk)

        with zipfile.ZipFile(out_apk, "r") as zf:
            so_entries = [n for n in zf.namelist() if n.startswith("lib/arm64-v8a/") and n.endswith(".so")]
        print(f"\n=== APK 构建成功 ===")
        print(f"路径: {out_apk}")
        print(f"体积: {out_apk.stat().st_size / (1024 * 1024):.2f} MiB ({out_apk.stat().st_size:,} 字节)")
        print(f"内置原生库 ({len(so_entries)} 个):")
        for name in sorted(so_entries):
            print(f"  - {name}")
    finally:
        subprocess.run(["subst", drive, "/D"], check=False)


if __name__ == "__main__":
    main()
