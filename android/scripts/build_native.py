"""交叉编译 Android arm64-v8a 的 llama.cpp（Vulkan GPU + ARM CPU 全特性变体）与 JNI 库。"""

import os
from pathlib import Path
import shutil
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[2]
LLAMA_SRC = ROOT / "finetune" / "llama_tools" / "llama.cpp"
JNI_SRC = ROOT / "android" / "app" / "src" / "main" / "cpp"
DEPS_DIR = ROOT / "finetune" / ".cache" / "android_vulkan_deps"
BUILD_DIR = ROOT / "finetune" / ".cache" / "android_native_build"
OUT_JNILIBS = ROOT / "android" / "app" / "src" / "main" / "jniLibs" / "arm64-v8a"

def _detect_ndk():
    env_ndk = os.environ.get("ANDROID_NDK_HOME") or os.environ.get("ANDROID_NDK_ROOT")
    if env_ndk:
        return Path(env_ndk)
    sdk = Path(os.environ.get("ANDROID_HOME") or os.environ.get("ANDROID_SDK_ROOT") or (Path.home() / "AppData" / "Local" / "Android" / "Sdk"))
    ndk_root = sdk / "ndk"
    if ndk_root.is_dir():
        versions = sorted((p for p in ndk_root.iterdir() if p.is_dir()), reverse=True)
        if versions:
            return versions[0]
    return ndk_root / "28.2.13676358"


NDK = _detect_ndk()
VS_BUILDTOOLS = Path(r"C:\Program Files (x86)\Microsoft Visual Studio\2022\BuildTools")
VCVARS = VS_BUILDTOOLS / r"VC\Auxiliary\Build\vcvars64.bat"
CMAKE_BIN = VS_BUILDTOOLS / r"Common7\IDE\CommonExtensions\Microsoft\CMake\CMake\bin"
NINJA_BIN = VS_BUILDTOOLS / r"Common7\IDE\CommonExtensions\Microsoft\CMake\Ninja"


def pick_drive():
    for letter in "LMNOPQRSTUVWX":
        if not Path(f"{letter}:\\").exists():
            return f"{letter}:"
    raise RuntimeError("没有可用虚拟盘符")


def main():
    if not LLAMA_SRC.is_dir():
        raise SystemExit(f"找不到 llama.cpp 源码：{LLAMA_SRC}")
    if not (DEPS_DIR / "include" / "vulkan" / "vulkan.hpp").is_file():
        raise SystemExit(f"找不到 Vulkan-Hpp 头文件：{DEPS_DIR}")

    drive = pick_drive()
    subprocess.run(["subst", drive, str(ROOT)], check=True)
    try:
        m_root = Path(drive + "\\")
        m_jni = m_root / "android" / "app" / "src" / "main" / "cpp"
        m_llama = m_root / "finetune" / "llama_tools" / "llama.cpp"
        m_deps = m_root / "finetune" / ".cache" / "android_vulkan_deps"
        m_build = m_root / "finetune" / ".cache" / "android_native_build"
        if "--clean" in sys.argv and m_build.exists():
            shutil.rmtree(m_build, ignore_errors=True)
        m_build.mkdir(parents=True, exist_ok=True)
        need_configure = not (m_build / "CMakeCache.txt").is_file()

        # 生成宿主机 MSVC toolchain 文件，供 ggml-vulkan 的 ExternalProject 编译 vulkan-shaders-gen.exe
        host_tc = m_build / "host-msvc-toolchain.cmake"
        host_tc.write_text(
            "set(CMAKE_SYSTEM_NAME Windows)\n"
            "set(CMAKE_BUILD_TYPE Release)\n"
            "set(CMAKE_C_COMPILER cl.exe)\n"
            "set(CMAKE_CXX_COMPILER cl.exe)\n"
            'set(CMAKE_C_FLAGS "/O2")\n'
            'set(CMAKE_CXX_FLAGS "/O2 /EHsc")\n'
            "set(CMAKE_FIND_ROOT_PATH_MODE_PROGRAM NEVER)\n"
            "set(CMAKE_FIND_ROOT_PATH_MODE_LIBRARY NEVER)\n"
            "set(CMAKE_FIND_ROOT_PATH_MODE_INCLUDE NEVER)\n",
            encoding="utf-8",
        )

        glslc = NDK / r"shader-tools\windows-x86_64\glslc.exe"
        libvulkan = NDK / r"toolchains\llvm\prebuilt\windows-x86_64\sysroot\usr\lib\aarch64-linux-android\28\libvulkan.so"
        android_tc = NDK / r"build\cmake\android.toolchain.cmake"

        cmake_args = [
            "cmake",
            "-G", "Ninja",
            "-S", m_jni.as_posix(),
            "-B", m_build.as_posix(),
            f"-DCMAKE_TOOLCHAIN_FILE={android_tc.as_posix()}",
            "-DANDROID_ABI=arm64-v8a",
            "-DANDROID_PLATFORM=android-28",
            "-DANDROID_STL=c++_shared",
            "-DCMAKE_BUILD_TYPE=Release",
            f"-DLLAMA_SRC={m_llama.as_posix()}",
            "-DBUILD_SHARED_LIBS=ON",
            "-DLLAMA_BUILD_COMMON=ON",
            "-DLLAMA_BUILD_TESTS=OFF",
            "-DLLAMA_BUILD_EXAMPLES=OFF",
            "-DLLAMA_BUILD_TOOLS=OFF",
            "-DLLAMA_BUILD_SERVER=OFF",
            "-DLLAMA_OPENSSL=OFF",
            "-DGGML_NATIVE=OFF",
            "-DGGML_BACKEND_DL=ON",
            "-DGGML_CPU_ALL_VARIANTS=ON",
            "-DGGML_CPU_KLEIDIAI=OFF",
            "-DGGML_OPENMP=OFF",
            "-DGGML_LLAMAFILE=OFF",
            "-DGGML_VULKAN=ON",
            f"-DVulkan_INCLUDE_DIR={(m_deps / 'include').as_posix()}",
            f"-DVulkan_LIBRARY={libvulkan.as_posix()}",
            f"-DVulkan_GLSLC_EXECUTABLE={glslc.as_posix()}",
            f"-DSPIRV-Headers_DIR={(m_deps / 'cmake' / 'SPIRV-Headers').as_posix()}",
            f"-DGGML_VULKAN_SHADERS_GEN_TOOLCHAIN={host_tc.as_posix()}",
        ]

        # 通过临时 bat 在 vcvars64 环境下执行 cmake configure + build
        bat = m_build / "run_build.bat"
        configure_cmd = subprocess.list2cmdline(cmake_args)
        all_cpu_cmd = subprocess.list2cmdline([
            "cmake", "--build", m_build.as_posix(), "-j", str(max(4, os.cpu_count() or 8)),
        ])
        log_file = m_build / "configure.log"
        steps = [
            "@echo off",
            f'call "{VCVARS}"',
            "if errorlevel 1 exit /b 1",
            f'set "PATH={CMAKE_BIN};{NINJA_BIN};%PATH%"',
        ]
        if need_configure:
            steps.extend([
                f'{configure_cmd} > "{log_file}" 2>&1',
                "set CFG_ERR=%ERRORLEVEL%",
                f'type "{log_file}"',
                "if not %CFG_ERR%==0 exit /b %CFG_ERR%",
            ])
        steps.extend([
            f"{all_cpu_cmd}",
            "if errorlevel 1 exit /b 1",
        ])
        bat.write_text("\n".join(steps) + "\n", encoding="utf-8", newline="\r\n")
        # 清洗子进程 PATH（Windows 下可能是 Path 或 PATH）中的乱码/非 ASCII 脏路径
        clean_env = {}
        raw_path = ""
        for k, v in os.environ.items():
            if k.lower() == "path":
                raw_path = (raw_path + ";" + v) if raw_path else v
            else:
                clean_env[k] = v
        clean_parts = []
        for entry in raw_path.split(";"):
            cleaned = entry.strip().strip('"')
            if cleaned and all(32 <= ord(ch) < 127 for ch in cleaned):
                clean_parts.append(cleaned)
        clean_env["PATH"] = ";".join(clean_parts)
        subprocess.run(["cmd.exe", "/c", str(bat)], cwd=str(m_build), env=clean_env, check=True)

        # 收集所有产出的 arm64-v8a .so 和 libc++_shared.so
        OUT_JNILIBS.mkdir(parents=True, exist_ok=True)
        for old in OUT_JNILIBS.glob("*.so"):
            old.unlink()

        strip_exe = NDK / r"toolchains\llvm\prebuilt\windows-x86_64\bin\llvm-strip.exe"
        copied = []
        for so in sorted(m_build.rglob("*.so")):
            if so.name.startswith(("libggml", "libllama", "liblongyu_jni")):
                dst = OUT_JNILIBS / so.name
                shutil.copy2(so, dst)
                if strip_exe.is_file():
                    subprocess.run([str(strip_exe), "--strip-unneeded", str(dst)], check=False)
                copied.append((so.name, dst.stat().st_size))

        cpp_shared = NDK / r"toolchains\llvm\prebuilt\windows-x86_64\sysroot\usr\lib\aarch64-linux-android\libc++_shared.so"
        dst_cpp = OUT_JNILIBS / "libc++_shared.so"
        shutil.copy2(cpp_shared, dst_cpp)
        if strip_exe.is_file():
            subprocess.run([str(strip_exe), "--strip-unneeded", str(dst_cpp)], check=False)
        copied.append(("libc++_shared.so", dst_cpp.stat().st_size))

        print("=== Android arm64-v8a native libs ready ===")
        total = 0
        for name, size in sorted(copied):
            total += size
            print(f"  {name:<35s} {size / (1024 * 1024):6.2f} MiB")
        print(f"Total: {len(copied)} files, {total / (1024 * 1024):.2f} MiB -> {OUT_JNILIBS}")
    finally:
        subprocess.run(["subst", drive, "/D"], check=False)


if __name__ == "__main__":
    main()
