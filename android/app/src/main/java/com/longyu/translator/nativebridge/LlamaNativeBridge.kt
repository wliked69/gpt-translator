package com.longyu.translator.nativebridge

/**
 * 与原生 C++ (llama.cpp Vulkan + ARM CPU) 交互的 JNI 桥接。
 */
object LlamaNativeBridge {
    @Volatile
    private var libraryLoaded = false

    interface TokenCallback {
        fun onToken(piece: String)
    }

    fun ensureLoaded() {
        if (!libraryLoaded) {
            synchronized(this) {
                if (!libraryLoaded) {
                    System.loadLibrary("longyu_jni")
                    libraryLoaded = true
                }
            }
        }
    }

    external fun nativeInit(nativeLibDir: String): String
    external fun nativeProbeDevices(): String
    external fun nativeLoadModel(
        modelPath: String,
        useGpu: Boolean,
        preferredDevice: String,
        nCtx: Int
    ): String

    external fun nativeGenerate(
        systemPrompt: String,
        userPrompt: String,
        maxTokens: Int,
        temperature: Float,
        seed: Int,
        presencePenalty: Float,
        callback: TokenCallback?
    ): String

    external fun nativeCancel()
    external fun nativeUnload()
}
