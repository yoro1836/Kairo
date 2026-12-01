@file:OptIn(com.google.ai.edge.litertlm.ExperimentalApi::class)

package com.kairo.agent.engine

import android.content.Context
import android.graphics.Bitmap
import android.net.Uri
import android.os.Environment
import android.provider.OpenableColumns
import android.util.Log
import com.google.ai.edge.litertlm.Backend
import com.google.ai.edge.litertlm.Content
import com.google.ai.edge.litertlm.Contents
import com.google.ai.edge.litertlm.Conversation
import com.google.ai.edge.litertlm.ConversationConfig
import com.google.ai.edge.litertlm.Engine
import com.google.ai.edge.litertlm.EngineConfig
import com.google.ai.edge.litertlm.ExperimentalFlags
import com.google.ai.edge.litertlm.Message
import com.google.ai.edge.litertlm.MessageCallback
import com.google.ai.edge.litertlm.ModelInfo
import com.google.ai.edge.litertlm.SamplerConfig
import com.google.ai.edge.litertlm.ThinkingConfig
import com.google.ai.edge.litertlm.OpenApiTool
import com.google.ai.edge.litertlm.tool
import com.google.gson.JsonParser
import com.kairo.agent.data.LocalAccelerator
import kotlinx.coroutines.CoroutineScope
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.Job
import kotlinx.coroutines.SupervisorJob
import kotlinx.coroutines.channels.awaitClose
import kotlinx.coroutines.delay
import kotlinx.coroutines.flow.Flow
import kotlinx.coroutines.flow.callbackFlow
import kotlinx.coroutines.flow.flowOn
import kotlinx.coroutines.launch
import kotlinx.coroutines.sync.Mutex
import kotlinx.coroutines.sync.withLock
import kotlinx.coroutines.withContext
import java.io.ByteArrayOutputStream
import java.io.File
import java.io.FileOutputStream
import java.util.concurrent.ConcurrentHashMap
import java.util.concurrent.atomic.AtomicBoolean

data class LiteRtLocalModel(
    val path: String,
    val displayName: String,
    val sizeBytes: Long,
    val supportsVision: Boolean = false,
    val supportsAudio: Boolean = false,
    val maxContextTokens: Int = 2048
)

/**
 * Pure-Kotlin helper utilities for LiteRT-LM model naming, vision backend routing,
 * and thinking-tag sanitization (unit-tested on JVM).
 */
object LiteRtLmModelUtils {
    private val THINK_BLOCK_REGEX = Regex("<think>[\\s\\S]*?</think>\\s*", RegexOption.IGNORE_CASE)
    private val UNCLOSED_THINK_REGEX = Regex("<think>[\\s\\S]*$", RegexOption.IGNORE_CASE)

    fun isSupportedModelFile(fileName: String): Boolean {
        val lower = fileName.lowercase()
        return lower.endsWith(".litertlm") || lower.endsWith(".task")
    }

    fun formatModelDisplayName(path: String): String {
        val name = File(path).name
        if (name.isBlank()) return "Local LiteRT-LM Model"
        return name
            .removeSuffix(".litertlm")
            .removeSuffix(".task")
            .replace('_', ' ')
            .trim()
    }

    fun formatShortModelName(path: String): String {
        val name = File(path).name
            .removeSuffix(".litertlm")
            .removeSuffix(".task")
            .trim()
        if (name.isBlank()) return "Local Model"
        val head = name.substringBefore('_').trim()
        return if (head.length >= 3) head else name.replace('_', ' ')
    }

    fun resolveVisionAccelerator(
        modelSupportsVision: Boolean,
        preferredAccelerator: LocalAccelerator
    ): LocalAccelerator? {
        if (!modelSupportsVision) return null
        return preferredAccelerator
    }

    fun sanitizeStreamChunk(accumulated: String, includeThinking: Boolean): String {
        if (includeThinking) return accumulated
        val withoutClosed = THINK_BLOCK_REGEX.replace(accumulated, "")
        return UNCLOSED_THINK_REGEX.replace(withoutClosed, "")
    }

    fun formatFileSize(bytes: Long): String {
        if (bytes <= 0L) return "0 B"
        val gb = bytes / (1024.0 * 1024.0 * 1024.0)
        if (gb >= 1.0) return "%.2f GB".format(gb)
        val mb = bytes / (1024.0 * 1024.0)
        return "%.0f MB".format(mb)
    }
}

/**
 * Embedded LiteRT-LM (0.20.0) on-device inference engine with Exynos 2400 NPU (ENN),
 * GPU, and multi-threaded CPU XNNPACK support, including multimodal VisionEncoder execution.
 *
 * Uses a process-wide cached [Engine] instance guarded by a [Mutex] so MainActivity and
 * AssistantOverlayActivity share one NPU ENN session without exceeding Exynos SysMMU DVA limits.
 */
class LiteRtLmLocalEngine(private val appContext: Context) {
    /** Failed NPU engines are intentionally never closed (see ensureEngineLoaded). */
    private val leakedNpuEngines = mutableListOf<Engine?>()


    private data class LoadedEngineKey(
        val modelPath: String,
        val accelerator: LocalAccelerator,
        val maxTokens: Int,
        val visionEnabled: Boolean
    )

    private data class ActiveEngineState(
        val key: LoadedEngineKey,
        val engine: Engine,
        val supportsVision: Boolean,
        val resolvedAccelerator: LocalAccelerator,
        val loadedAtMs: Long = android.os.SystemClock.elapsedRealtime(),
        @Volatile var decoderExecuted: Boolean = false,
        @Volatile var visionExecuted: Boolean = false
    ) {
        /**
         * Samsung npu-session.c ABBA deadlock only happens if a >=16 MiB IMB session is closed
         * BEFORE its first execution (while imb_async_work is pending). Only close an NPU engine
         * once every opened modality has executed at least once and >=5s have elapsed since load.
         */
        fun isSafeToClose(): Boolean {
            if (resolvedAccelerator != LocalAccelerator.NPU) return true
            val ageOk = (android.os.SystemClock.elapsedRealtime() - loadedAtMs) >= 5_000L
            return ageOk && decoderExecuted && (!key.visionEnabled || visionExecuted)
        }
    }

    fun modelsDir(): File {
        val base = appContext.getExternalFilesDir("models") ?: File(appContext.filesDir, "models")
        if (!base.exists()) base.mkdirs()
        return base
    }

    suspend fun discoverModels(extraSelectedPath: String = ""): List<LiteRtLocalModel> = withContext(Dispatchers.IO) {
        val candidates = linkedMapOf<String, File>()

        fun scanDir(dir: File?) {
            if (dir == null || !dir.isDirectory) return
            dir.listFiles()?.forEach { f ->
                if (f.isFile && f.canRead() && f.length() > 1_000_000L && LiteRtLmModelUtils.isSupportedModelFile(f.name)) {
                    candidates[f.absolutePath] = f
                }
            }
        }

        scanDir(modelsDir())
        runCatching {
            val downloads = Environment.getExternalStoragePublicDirectory(Environment.DIRECTORY_DOWNLOADS)
            scanDir(downloads)
            scanDir(File(downloads, "models"))
        }

        if (extraSelectedPath.isNotBlank()) {
            val f = File(extraSelectedPath)
            if (f.isFile && f.canRead()) {
                candidates[f.absolutePath] = f
            }
        }

        candidates.values
            .sortedByDescending { it.lastModified() }
            .map { file -> inspectModelFile(file) }
    }

    fun inspectModelFile(file: File): LiteRtLocalModel {
        val cacheKey = "${file.absolutePath}|${file.lastModified()}|${file.length()}"
        modelInfoCache[cacheKey]?.let { return it }

        var supportsVision = false
        var supportsAudio = false
        var maxCtx = 2048
        runCatching {
            ModelInfo.from(file.absolutePath).use { info ->
                val mod = info.inputModalities()
                supportsVision = mod.vision
                supportsAudio = mod.audio
                val ctx = info.maxContextTokens()
                if (ctx > 0) maxCtx = ctx
            }
        }.onFailure { err ->
            Log.w(TAG, "ModelInfo inspection skipped for ${file.name}: ${err.message}")
            // Heuristic fallback from filename if native metadata probe fails on host/old format
            val lower = file.name.lowercase()
            if (lower.contains("-vl") || lower.contains("_vl") || lower.contains("vision")) {
                supportsVision = true
            }
        }
        val inspected = LiteRtLocalModel(
            path = file.absolutePath,
            displayName = LiteRtLmModelUtils.formatModelDisplayName(file.absolutePath),
            sizeBytes = file.length(),
            supportsVision = supportsVision,
            supportsAudio = supportsAudio,
            maxContextTokens = maxCtx
        )
        modelInfoCache[cacheKey] = inspected
        return inspected
    }

    suspend fun importModelFromUri(
        uri: Uri,
        onProgress: (copiedBytes: Long, totalBytes: Long) -> Unit = { _, _ -> }
    ): Result<LiteRtLocalModel> = withContext(Dispatchers.IO) {
        runCatching {
            var fileName = "imported_model.litertlm"
            var totalBytes = -1L
            appContext.contentResolver.query(uri, null, null, null, null)?.use { cursor ->
                val nameIdx = cursor.getColumnIndex(OpenableColumns.DISPLAY_NAME)
                val sizeIdx = cursor.getColumnIndex(OpenableColumns.SIZE)
                if (cursor.moveToFirst()) {
                    if (nameIdx >= 0) {
                        val queried = cursor.getString(nameIdx)
                        if (!queried.isNullOrBlank()) fileName = queried
                    }
                    if (sizeIdx >= 0 && !cursor.isNull(sizeIdx)) {
                        totalBytes = cursor.getLong(sizeIdx)
                    }
                }
            }
            if (!LiteRtLmModelUtils.isSupportedModelFile(fileName)) {
                fileName = "$fileName.litertlm"
            }
            val safeName = fileName.replace(Regex("[^a-zA-Z0-9._-]"), "_")
            val destFile = File(modelsDir(), safeName)
            val tmpFile = File(modelsDir(), "$safeName.part")

            appContext.contentResolver.openInputStream(uri)?.use { input ->
                FileOutputStream(tmpFile).use { output ->
                    val buffer = ByteArray(1024 * 1024)
                    var copied = 0L
                    var read: Int
                    while (input.read(buffer).also { read = it } != -1) {
                        output.write(buffer, 0, read)
                        copied += read
                        onProgress(copied, totalBytes)
                    }
                    output.fd.sync()
                }
            } ?: throw IllegalStateException("Unable to open selected model file.")

            if (destFile.exists()) destFile.delete()
            if (!tmpFile.renameTo(destFile)) {
                tmpFile.copyTo(destFile, overwrite = true)
                tmpFile.delete()
            }
            inspectModelFile(destFile)
        }
    }

    suspend fun deleteModel(modelPath: String): Result<String> = withContext(Dispatchers.IO) {
        runCatching {
            val file = File(modelPath)
            val displayName = LiteRtLmModelUtils.formatModelDisplayName(modelPath)
            if (!file.exists()) {
                return@runCatching "Removed missing entry ($displayName)"
            }
            // If a non-NPU engine is loaded for this file, release it cleanly; for NPU, avoid early
            // close() due to Samsung npu-session.c ABBA deadlock — simply detach shared handle and unlink.
            engineMutex.withLock {
                val cur = sharedActiveEngine
                if (cur != null && cur.key.modelPath == modelPath) {
                    if (cur.resolvedAccelerator == LocalAccelerator.NPU) {
                        leakedNpuEngines.add(cur.engine)
                        sharedActiveEngine = null
                    } else {
                        releaseSharedEngineLocked()
                    }
                }
            }
            val deleted = file.delete()
            if (!deleted && file.exists()) {
                throw IllegalStateException("Cannot delete ${file.name} (check storage permission or delete from file manager)")
            }
            // Also clean up associated XNNPACK weight cache files
            val cacheDir = File(appContext.cacheDir, "litertlm_cache")
            if (cacheDir.isDirectory) {
                cacheDir.listFiles()?.forEach { cf ->
                    if (cf.name.startsWith(file.name)) {
                        runCatching { cf.delete() }
                    }
                }
            }
            "Deleted $displayName"
        }
    }

    suspend fun isModelReady(modelPath: String): Boolean = withContext(Dispatchers.IO) {
        if (modelPath.isBlank()) return@withContext false
        val file = File(modelPath)
        file.isFile && file.canRead() && file.length() > 1_000_000L
    }

    suspend fun warmup(modelPath: String, accelerator: LocalAccelerator): Result<String> = withContext(Dispatchers.IO) {
        runCatching {
            val active = ensureEngineLoaded(modelPath, accelerator, needVision = false)
            val visionTag = if (active.supportsVision) " + Vision (lazy)" else ""
            "Ready on ${active.resolvedAccelerator.shortLabel}$visionTag (${LiteRtLmModelUtils.formatModelDisplayName(modelPath)})"
        }
    }

    fun resetConversation() {
        synchronized(conversationLock) {
            runCatching { sharedConversation?.close() }
            sharedConversation = null
            sharedConversationKey = null
            sharedConversationTurns = 0
        }
    }

    fun streamResponse(
        modelPath: String,
        accelerator: LocalAccelerator,
        userQuery: String,
        image: Bitmap? = null,
        thinkHarder: Boolean = false,
        systemInstruction: String = "",
        conversationKey: String? = null,
        nativeTools: List<String> = emptyList(),
        toolResponseName: String? = null
    ): Flow<String> = callbackFlow {
        if (modelPath.isBlank()) {
            close(IllegalStateException("No local .litertlm model selected. Open the Model menu to pick or import an Exynos NPU .litertlm model."))
            return@callbackFlow
        }

        // Cancel any pending idle/background unload while an inference is active
        cancelScheduledUnloads()

        val cancelled = AtomicBoolean(false)
        var conversation: Conversation? = null
        var shouldKeepConversation = false

        val activeState = try {
            ensureEngineLoaded(modelPath, accelerator, needVision = (image != null))
        } catch (t: Throwable) {
            close(
                IllegalStateException(
                    "Failed to initialize LiteRT-LM (${accelerator.shortLabel}) for ${File(modelPath).name}: ${t.message}",
                    t
                )
            )
            return@callbackFlow
        }

        inferenceMutex.withLock {
            if (cancelled.get()) {
                close()
                return@withLock
            }
            try {
                val fullConvKey = conversationKey?.let {
                    "$it|${activeState.key.modelPath}|${activeState.resolvedAccelerator}|${activeState.key.visionEnabled}|$thinkHarder|$systemInstruction|${nativeTools.hashCode()}"
                }
                val conv: Conversation = synchronized(conversationLock) {
                    val existing = sharedConversation
                    if (fullConvKey != null &&
                        existing != null &&
                        sharedConversationKey == fullConvKey &&
                        sharedConversationTurns < 10
                    ) {
                        shouldKeepConversation = true
                        existing
                    } else {
                        runCatching { existing?.close() }
                        sharedConversation = null
                        sharedConversationKey = null
                        sharedConversationTurns = 0
                        val sampler = SamplerConfig(
                            topK = 40,
                            topP = 0.95,
                            temperature = if (thinkHarder) 0.2 else 0.4
                        )
                        // Gemma-style bundles (TF_LITE_AUX) run on LiteRT-LM's NPU executor, whose
                        // fast path is in-executor greedy argmax over the int16 logits (what Box uses).
                        // A SamplerConfig forces dequantizing all 262k logits on the CPU every token.
                        val npuExecutorModel = activeState.resolvedAccelerator == LocalAccelerator.NPU &&
                            isAuxNpuModel(activeState.key.modelPath)
                        val convConfig = ConversationConfig(
                            systemInstruction = systemInstruction.takeIf { it.isNotBlank() }?.let { Contents.of(Content.Text(it)) },
                            tools = nativeTools.map { spec -> tool(JsonSpecTool(spec)) },
                            samplerConfig = if (npuExecutorModel) null else sampler,
                            // Kairo executes tools itself (permission prompts, Android APIs), so the
                            // SDK only renders the tool specs into the model's native chat template.
                            automaticToolCalling = false,
                            thinkingConfig = ThinkingConfig(enableThinking = thinkHarder)
                        )
                        val created = activeState.engine.createConversation(convConfig)
                        if (fullConvKey != null) {
                            sharedConversation = created
                            sharedConversationKey = fullConvKey
                            sharedConversationTurns = 0
                            shouldKeepConversation = true
                        }
                        created
                    }
                }
                conversation = conv

                val sendingImage = image != null && activeState.supportsVision && activeState.key.visionEnabled
                val contentItems = buildList<Content> {
                    if (sendingImage && image != null) {
                        val bytes = encodeBitmapForVision(image)
                        add(Content.ImageBytes(bytes))
                    }
                    add(Content.Text(userQuery))
                }
                val contents = Contents.of(contentItems)
                val outgoing: Message = if (toolResponseName != null) {
                    val payload: Any = runCatching { JsonParser.parseString(userQuery) }
                        .getOrNull()
                        ?.takeIf { it.isJsonObject || it.isJsonArray }
                        ?: userQuery
                    Message.tool(Contents.of(Content.ToolResponse(toolResponseName, payload)))
                } else {
                    Message.user(contents)
                }

                val doneSignal = kotlinx.coroutines.CompletableDeferred<Throwable?>()
                val rawBuffer = StringBuilder()
                var lastEmitted = ""
                var callbackCount = 0
                var textChars = 0
                var toolCallCount = 0
                var channelChars = 0

                val reqStartMs = System.currentTimeMillis()
                var loggedFirstToken = false
                Log.i(
                    TAG,
                    "streamResponse start: promptChars=${userQuery.length}, sysChars=${systemInstruction.length}, toolSpecs=${nativeTools.size}, toolResponse=${toolResponseName != null}, hasImage=$sendingImage, reusedConv=${sharedConversationTurns > 0 && shouldKeepConversation}, think=$thinkHarder"
                )

                conv.sendMessageAsync(
                    outgoing,
                    callback = object : MessageCallback {
                        override fun onMessage(message: Message) {
                            if (cancelled.get()) return
                            callbackCount++
                            val text = extractMessageText(message)
                            textChars += text.length
                            toolCallCount += message.toolCalls.size
                            channelChars += message.channels.values.sumOf { it.length }
                            val delta = text + toolCallsAsLfmXml(message)
                            if (delta.isNotEmpty()) {
                                if (!loggedFirstToken) {
                                    loggedFirstToken = true
                                    activeState.decoderExecuted = true
                                    if (sendingImage) activeState.visionExecuted = true
                                    Log.i(TAG, "streamResponse first token in ${System.currentTimeMillis() - reqStartMs} ms")
                                }
                                rawBuffer.append(delta)
                                val visible = LiteRtLmModelUtils.sanitizeStreamChunk(
                                    accumulated = rawBuffer.toString(),
                                    includeThinking = thinkHarder
                                )
                                if (visible.length > lastEmitted.length && visible.startsWith(lastEmitted)) {
                                    val newSlice = visible.substring(lastEmitted.length)
                                    lastEmitted = visible
                                    if (newSlice.isNotEmpty()) trySend(newSlice)
                                } else if (visible != lastEmitted && visible.isNotEmpty()) {
                                    // Rare edge case when a closing </think> tag cleans earlier text
                                    lastEmitted = visible
                                    trySend(visible)
                                }
                            }
                        }

                        override fun onDone() {
                            runCatching {
                                val b = conv.getBenchmarkInfo()
                                Log.i(
                                    TAG,
                                    "bench: prefill ${b.lastPrefillTokenCount} tok @ ${"%.2f".format(b.lastPrefillTokensPerSecond)} tok/s, " +
                                        "decode ${b.lastDecodeTokenCount} tok @ ${"%.2f".format(b.lastDecodeTokensPerSecond)} tok/s, " +
                                        "ttft ${"%.2f".format(b.timeToFirstTokenInSecond)}s, marks=${b.markDurationsInSecond}"
                                )
                            }
                            activeState.decoderExecuted = true
                            if (sendingImage) activeState.visionExecuted = true
                            Log.i(
                                TAG,
                                "streamResponse done: chars=${rawBuffer.length}, visibleChars=${lastEmitted.length}, " +
                                    "callbacks=$callbackCount, textChars=$textChars, toolCalls=$toolCallCount, " +
                                    "channelChars=$channelChars in ${System.currentTimeMillis() - reqStartMs} ms"
                            )
                            doneSignal.complete(null)
                        }

                        override fun onError(throwable: Throwable) {
                            Log.w(TAG, "streamResponse error after ${System.currentTimeMillis() - reqStartMs} ms: ${throwable.message}", throwable)
                            doneSignal.complete(throwable)
                        }
                    },
                    thinkingConfig = ThinkingConfig(enableThinking = thinkHarder)
                )

                val err = doneSignal.await()
                if (err != null) {
                    if (shouldKeepConversation) {
                        resetConversation()
                    }
                    if (!cancelled.get()) close(err)
                } else {
                    if (shouldKeepConversation && !cancelled.get()) {
                        synchronized(conversationLock) {
                            sharedConversationTurns += 1
                        }
                    } else if (cancelled.get() && shouldKeepConversation) {
                        resetConversation()
                    }
                    close()
                }
            } catch (t: Throwable) {
                if (shouldKeepConversation) {
                    resetConversation()
                }
                if (!cancelled.get()) {
                    close(t)
                }
            } finally {
                if (!shouldKeepConversation) {
                    runCatching { conversation?.close() }
                }
                conversation = null
                scheduleIdleUnload()
            }
        }

        awaitClose {
            cancelled.set(true)
            runCatching { conversation?.cancelProcess() }
        }
    }.flowOn(Dispatchers.IO)

    private suspend fun ensureEngineLoaded(
        modelPath: String,
        requestedAccelerator: LocalAccelerator,
        needVision: Boolean
    ): ActiveEngineState = engineMutex.withLock {
        val file = File(modelPath)
        if (!file.isFile || !file.canRead()) {
            throw IllegalStateException("Model file not found or unreadable: $modelPath")
        }

        val info = inspectModelFile(file)
        val maxTokens = info.maxContextTokens.coerceIn(512, 4096)
        val wantVision = needVision && info.supportsVision

        val current = sharedActiveEngine
        // Reuse currently loaded engine if same model+accel+maxTokens AND it already satisfies vision need
        // (e.g. a vision-enabled engine also handles subsequent text-only turns with zero reload!)
        if (current != null &&
            current.engine.isInitialized() &&
            current.key.modelPath == file.absolutePath &&
            current.key.accelerator == requestedAccelerator &&
            current.key.maxTokens == maxTokens &&
            (!wantVision || current.key.visionEnabled)
        ) {
            return@withLock current
        }

        val key = LoadedEngineKey(file.absolutePath, requestedAccelerator, maxTokens, wantVision)

        // Release any previous NPU/ENN model BEFORE opening the new one to stay inside 2 GiB SysMMU DVA!
        if (current != null && current.resolvedAccelerator == LocalAccelerator.NPU && current.decoderExecuted) {
            val elapsed = android.os.SystemClock.elapsedRealtime() - current.loadedAtMs
            if (elapsed < 5_000L) {
                delay(5_000L - elapsed)
            }
        }
        releaseSharedEngineSafelyLocked("reload_for_${if (wantVision) "vision" else "text"}")

        val nativeLibDir = appContext.applicationInfo.nativeLibraryDir
        val cacheDir = File(appContext.cacheDir, "litertlm_cache").apply { mkdirs() }.absolutePath

        fun buildBackend(accel: LocalAccelerator): Backend = when (accel) {
            LocalAccelerator.NPU -> Backend.NPU(nativeLibDir)
            LocalAccelerator.GPU -> Backend.GPU()
            LocalAccelerator.CPU -> Backend.CPU(threadCount = 6)
        }

        val visionAccel = if (wantVision) {
            LiteRtLmModelUtils.resolveVisionAccelerator(true, requestedAccelerator)
        } else {
            null
        }

        // Primary attempt with requested accelerator (e.g. Exynos 2400 NPU)
        val attempts = buildList {
            add(requestedAccelerator to visionAccel)
            // CPU fallback only for GPU. After an NPU failure we must NOT keep opening/closing models:
            // the Samsung NPU driver deadlocks the whole NPU (enn_aidl-service) when sessions are closed early.
            if (requestedAccelerator == LocalAccelerator.GPU) {
                add(LocalAccelerator.CPU to if (wantVision) LocalAccelerator.CPU else null)
            }
        }

        var lastError: Throwable? = null
        for ((mainAccel, visAccel) in attempts) {
            var candidate: Engine? = null
            try {
                Log.i(
                    TAG,
                    "Initializing LiteRT-LM: model=${file.name}, main=$mainAccel, vision=$visAccel, nativeLibDir=$nativeLibDir"
                )
                val cfg = EngineConfig(
                    modelPath = file.absolutePath,
                    backend = buildBackend(mainAccel),
                    visionBackend = visAccel?.let { buildBackend(it) },
                    audioBackend = null,
                    maxNumTokens = maxTokens,
                    maxNumImages = if (visAccel != null) 1 else null,
                    cacheDir = cacheDir
                )
                // A/B switch for the Samsung dispatch model-load path: if the marker file
                // /sdcard/Download/kairo_npu_memload exists, open ENN models from memory (old Box path)
                // instead of by file descriptor. Read by the dispatch at model-open time.
                val memLoad = File("/sdcard/Download/kairo_npu_memload").exists()
                // Opt in for a Gemma NPU comparison and keep the SDK/model default otherwise.
                val handwrittenKvUpdate = mainAccel == LocalAccelerator.NPU &&
                    isAuxNpuModel(file.absolutePath) &&
                    File("/sdcard/Download/kairo_npu_handwritten_kv").exists()
                runCatching {
                    @OptIn(com.google.ai.edge.litertlm.ExperimentalApi::class)
                    run {
                        com.google.ai.edge.litertlm.ExperimentalFlags.enableBenchmark = true
                        com.google.ai.edge.litertlm.ExperimentalFlags.enableNeonForNpuGreedySampling = true
                    }
                }
                runCatching {
                    if (memLoad) android.system.Os.setenv("LITERT_SAMSUNG_FORCE_MEMORY_LOAD", "1", true)
                    else android.system.Os.unsetenv("LITERT_SAMSUNG_FORCE_MEMORY_LOAD")
                }
                Log.i(
                    TAG,
                    "Samsung dispatch model load: ${if (memLoad) "memory" else "fd"}, handwrittenKv=$handwrittenKvUpdate"
                )
                candidate = Engine(cfg)
                val t0 = android.os.SystemClock.elapsedRealtime()
                val previousKvUpdate = ExperimentalFlags.useHwCacheUpdateForNpu
                try {
                    if (handwrittenKvUpdate) ExperimentalFlags.useHwCacheUpdateForNpu = true
                    candidate.initialize()
                } finally {
                    ExperimentalFlags.useHwCacheUpdateForNpu = previousKvUpdate
                }
                Log.i(TAG, "LiteRT-LM ready: main=$mainAccel vision=$visAccel in ${android.os.SystemClock.elapsedRealtime() - t0} ms")
                val loaded = ActiveEngineState(
                    key = key,
                    engine = candidate,
                    supportsVision = info.supportsVision,
                    resolvedAccelerator = mainAccel
                )
                sharedActiveEngine = loaded
                return@withLock loaded
            } catch (t: Throwable) {
                Log.w(TAG, "LiteRT-LM init failed for main=$mainAccel vision=$visAccel: ${t.message}", t)
                lastError = t
                if (mainAccel == LocalAccelerator.NPU || visAccel == LocalAccelerator.NPU) {
                    // Samsung NPU driver (npu-session.c: imb_alloc_lock vs global_lock) deadlocks if NPU
                    // sessions are closed while async IMB allocation runs. Leak the failed engine instead
                    // of closing it, and stop here so the error is shown instead of retrying.
                    leakedNpuEngines.add(candidate)
                    break
                }
                runCatching { candidate?.close() }
            }
        }

        throw lastError ?: IllegalStateException("Failed to initialize LiteRT-LM engine.")
    }

    private fun extractMessageText(message: Message): String {
        val parts = message.contents.contents
        if (parts.isEmpty()) return ""
        return buildString {
            for (part in parts) {
                if (part is Content.Text) {
                    append(part.text)
                }
            }
        }
    }

    /** Bundles with a TF_LITE_AUX section (Gemma NPU builds) use LiteRT-LM's dedicated NPU executor. */
    private fun isAuxNpuModel(modelPath: String): Boolean =
        File(modelPath).name.lowercase().contains("gemma")

    /** If the SDK already parsed tool calls, re-emit them as LFM XML so the agent parser sees them. */
    private fun toolCallsAsLfmXml(message: Message): String {
        val calls = message.toolCalls
        if (calls.isEmpty()) return ""
        return buildString {
            for (call in calls) {
                append("<tool_call><function=").append(call.name).append(">")
                for ((k, v) in call.arguments) {
                    val value = when (v) {
                        is Map<*, *>, is List<*> -> com.google.gson.Gson().toJson(v)
                        else -> v.toString()
                    }
                    append("<parameter=").append(k).append(">").append(value).append("</parameter>")
                }
                append("</function></tool_call>")
            }
        }
    }

    /** Tool spec rendered by the SDK into the chat template; execution is done by Kairo. */
    private class JsonSpecTool(private val spec: String) : OpenApiTool {
        override fun getToolDescriptionJsonString(): String = spec
        override fun execute(paramsJsonString: String): String =
            """{"error":"executed by Kairo agent"}"""
    }

    private fun encodeBitmapForVision(bitmap: Bitmap): ByteArray {
        // Resize directly to VisionEncoder's native 512x512 from the full decoded bitmap
        // (avoids shrinking a tall screenshot's width below 512px then upscaling) and use
        // lossless PNG so small Korean/English OCR strokes have zero JPEG artifacts.
        val target = 512
        val scaled = if (bitmap.width != target || bitmap.height != target) {
            Bitmap.createScaledBitmap(bitmap, target, target, true)
        } else {
            bitmap
        }
        val baos = ByteArrayOutputStream()
        scaled.compress(Bitmap.CompressFormat.PNG, 100, baos)
        if (scaled !== bitmap) scaled.recycle()
        return baos.toByteArray()
    }

    suspend fun release() {
        engineMutex.withLock {
            releaseSharedEngineSafelyLocked("explicit_release")
        }
    }

    companion object {
        private const val TAG = "KairoLiteRtLm"
        private const val IDLE_UNLOAD_MS = 60_000L
        private const val BACKGROUND_UNLOAD_DELAY_MS = 10_000L

        private val engineMutex = Mutex()
        private val inferenceMutex = Mutex()
        private val conversationLock = Any()
        private val timerLock = Any()
        private val lifecycleScope = CoroutineScope(SupervisorJob() + Dispatchers.IO)
        private val modelInfoCache = ConcurrentHashMap<String, LiteRtLocalModel>()

        @Volatile
        private var sharedActiveEngine: ActiveEngineState? = null
        @Volatile
        private var sharedConversation: Conversation? = null
        @Volatile
        private var sharedConversationKey: String? = null
        @Volatile
        private var sharedConversationTurns: Int = 0
        @Volatile
        private var idleUnloadJob: Job? = null
        @Volatile
        private var backgroundUnloadJob: Job? = null

        private fun cancelScheduledUnloads() {
            synchronized(timerLock) {
                idleUnloadJob?.cancel()
                idleUnloadJob = null
                backgroundUnloadJob?.cancel()
                backgroundUnloadJob = null
            }
        }

        private fun scheduleIdleUnload() {
            synchronized(timerLock) {
                idleUnloadJob?.cancel()
                idleUnloadJob = lifecycleScope.launch {
                    delay(IDLE_UNLOAD_MS)
                    tryAutoUnload("idle_60s")
                }
            }
        }

        fun onAppForegrounded() {
            synchronized(timerLock) {
                backgroundUnloadJob?.cancel()
                backgroundUnloadJob = null
            }
        }

        fun onAppBackgrounded() {
            synchronized(timerLock) {
                backgroundUnloadJob?.cancel()
                backgroundUnloadJob = lifecycleScope.launch {
                    delay(BACKGROUND_UNLOAD_DELAY_MS)
                    tryAutoUnload("background")
                }
            }
        }

        private suspend fun tryAutoUnload(reason: String) {
            if (inferenceMutex.isLocked) {
                Log.i(TAG, "Skip auto-unload ($reason): inference is active")
                return
            }
            if (!inferenceMutex.tryLock()) return
            try {
                engineMutex.withLock {
                    releaseSharedEngineSafelyLocked(reason)
                }
            } finally {
                inferenceMutex.unlock()
            }
        }

        private fun releaseSharedEngineSafelyLocked(reason: String) {
            val prev = sharedActiveEngine ?: return
            synchronized(conversationLock) {
                runCatching { sharedConversation?.close() }
                sharedConversation = null
                sharedConversationKey = null
                sharedConversationTurns = 0
            }
            if (!prev.isSafeToClose()) {
                Log.w(
                    TAG,
                    "Deferring NPU close ($reason) because an opened NPU session has not executed yet (decoder=${prev.decoderExecuted}, vision=${prev.visionExecuted})"
                )
                return
            }
            sharedActiveEngine = null
            val t0 = android.os.SystemClock.elapsedRealtime()
            runCatching { prev.engine.close() }
                .onSuccess {
                    Log.i(TAG, "LiteRT-LM unloaded ($reason) in ${android.os.SystemClock.elapsedRealtime() - t0} ms")
                }
                .onFailure { err ->
                    Log.w(TAG, "LiteRT-LM close warning ($reason): ${err.message}")
                }
        }

        private fun releaseSharedEngineLocked() {
            releaseSharedEngineSafelyLocked("release")
        }

        fun shutdownSharedSync() {
            cancelScheduledUnloads()
            synchronized(conversationLock) {
                runCatching { sharedConversation?.close() }
                sharedConversation = null
                sharedConversationKey = null
                sharedConversationTurns = 0
            }
            val prev = sharedActiveEngine
            sharedActiveEngine = null
            if (prev != null && prev.isSafeToClose()) {
                runCatching { prev.engine.close() }
            }
        }
    }
}
