package com.kairo.agent.agent

import android.graphics.Bitmap
import com.kairo.agent.data.AgentSettings
import com.kairo.agent.data.LocalAccelerator
import com.kairo.agent.engine.GemmaAssistantEngine
import kotlinx.coroutines.flow.Flow
import kotlinx.coroutines.flow.flow

data class NerdStats(
    val tokensPerSec: Float = 0f,
    val ttftMs: Long = 0L,
    val ramUsedMb: Long = 0L
)

sealed interface AgentStreamEvent {
    data class PartialText(val text: String, val stats: NerdStats) : AgentStreamEvent
    data class RunningTool(val toolName: String) : AgentStreamEvent
    data class ToolCompleted(val summary: String, val success: Boolean) : AgentStreamEvent
    data class Finished(
        val finalText: String,
        val actionSummary: String?,
        val actionSuccess: Boolean,
        val stats: NerdStats,
        val attachedImage: Bitmap? = null
    ) : AgentStreamEvent
}

/**
 * Runs a multi-turn, two-step on-device agent loop with:
 * - Conversation history retention
 * - Persona switching
 * - Automatic <memory> extraction
 * - Live tok/s, TTFT, and RAM stats
 */
class AgentRunner(
    private val engine: GemmaAssistantEngine,
    private val tools: AndroidAgentTools
) {
    fun run(
        userPrompt: String,
        image: Bitmap? = null,
        screenText: String? = null,
        conversationHistory: List<Pair<String, String>> = emptyList(),
        persona: AgentPersona = AgentPersona.DEFAULT,
        thinkHarder: Boolean = false,
        settings: AgentSettings = AgentSettings(),
        incognito: Boolean = false,
        confirmDangerousTool: (suspend (toolName: String, detail: String) -> Boolean)? = null
    ): Flow<AgentStreamEvent> = flow {
        val startMs = System.currentTimeMillis()
        var firstTokenMs = 0L
        var chunkCount = 0

        val route = classifyIntent(userPrompt, !screenText.isNullOrBlank())
        val baseRoutedPrompt = when (route) {
            MicroAgentRoute.TOOL_ACTION -> "$userPrompt\n[Router: Focus on accurate JSON tool-calling.]"
            MicroAgentRoute.SUMMARIZE -> "$userPrompt\n[Router: Focus on concise, structured summarization.]"
            MicroAgentRoute.MEMORY_QUERY -> "$userPrompt\n[Router: Check local memory/ephemeral clipboard if relevant.]"
            MicroAgentRoute.GENERAL -> userPrompt
        }

        val isComplex = userPrompt.split(Regex("\\s+")).count { it.isNotEmpty() } >= 10 ||
            userPrompt.lowercase().containsAny("compare", "plan", "analyze", "step by step", "pros and cons")
        val routedPrompt = if (settings.multiAgentEnabled && isComplex) {
            emit(AgentStreamEvent.RunningTool("multi_agent_planner"))
            val plannerNotes = StringBuilder()
            engine.streamResponse(
                userQuery = "You are Kairo Planner Sub-Agent. Briefly list 3 concise steps or key angles to answer this user request accurately:\n$userPrompt",
                thinkHarder = false,
                settings = settings
            ).collect { chunk -> plannerNotes.append(chunk) }
            emit(AgentStreamEvent.ToolCompleted("Planner sub-agent shared 3-step brief", true))
            "$baseRoutedPrompt\n[Planner Sub-Agent Brief: ${plannerNotes.toString().take(500)}]"
        } else {
            baseRoutedPrompt
        }

        val isLocalLiteRt = settings.backendMode == com.kairo.agent.data.EngineBackendMode.LITERT_LM ||
            (settings.backendMode == com.kairo.agent.data.EngineBackendMode.AUTO && settings.liteRtModelPath.isNotBlank())
        val explicitToolMatch = Regex("""(?:^|\s)[/@]([a-z_]{3,})\b""").find(userPrompt.trim())

        val compactPrompt = isLocalLiteRt &&
            java.io.File(settings.liteRtModelPath).name.contains("gemma", ignoreCase = true)
        // Gemma on Exynos can stop before emitting text after the tool preface, even for a greeting.
        // Keep the preface for tool requests and leave ordinary chat on the plain NPU path.
        val gemmaNpuChat = compactPrompt &&
            settings.liteRtAccelerator == LocalAccelerator.NPU &&
            (route == MicroAgentRoute.GENERAL || route == MicroAgentRoute.SUMMARIZE) &&
            explicitToolMatch == null
        val plainPrompt = gemmaNpuChat ||
            (isLocalLiteRt && java.io.File("/sdcard/Download/kairo_plain_prompt").exists())
        val nativeSystemInstruction = if (isLocalLiteRt && !plainPrompt && compactPrompt) {
            "You are Kairo. Use tools for phone info/actions."
        } else if (isLocalLiteRt && !plainPrompt) {
            tools.buildLocalSystemInstruction(
                persona = persona,
                rootPowerMode = settings.rootPowerMode,
                preferredLanguage = settings.preferredLanguage,
                incognito = incognito
            )
        } else {
            ""
        }
        val initialPrompt = if (isLocalLiteRt) {
            buildString {
                if (!screenText.isNullOrBlank()) {
                    appendLine("Screen text:")
                    appendLine(screenText.take(600))
                    appendLine()
                }
                append(userPrompt)
                if (explicitToolMatch != null) {
                    val toolName = explicitToolMatch.groupValues[1]
                    val spec = LocalToolCatalog.search(toolName, rootPowerMode = settings.rootPowerMode, maxResults = 2)
                    append("\nMatching tool:\n$spec\nCall run_action with tool=$toolName.")
                }
            }
        } else {
            tools.buildAgentPrompt(
                userMessage = routedPrompt,
                screenText = screenText,
                conversationHistory = conversationHistory,
                persona = persona,
                rootPowerMode = settings.rootPowerMode,
                preferredLanguage = settings.preferredLanguage,
                incognito = incognito
            )
        }
        val localConversationKey = if (isLocalLiteRt) {
            "agent_${persona.name}_${incognito}_${settings.rootPowerMode}_${settings.preferredLanguage}"
        } else {
            null
        }
        val nativeTools = when {
            !isLocalLiteRt || plainPrompt -> emptyList()
            compactPrompt -> LocalToolCatalog.nativeToolSpecsCompact()
            else -> LocalToolCatalog.nativeToolSpecs()
        }
        val firstTurnRaw = StringBuilder()

        engine.streamResponse(
            userQuery = initialPrompt,
            image = image,
            thinkHarder = thinkHarder,
            settings = settings,
            systemInstruction = nativeSystemInstruction,
            conversationKey = localConversationKey,
            nativeTools = nativeTools
        ).collect { chunk ->
            if (firstTokenMs == 0L) firstTokenMs = System.currentTimeMillis()
            chunkCount += if (isLocalLiteRt) {
                1
            } else {
                chunk.split(Regex("\\s+")).count { it.isNotEmpty() }.coerceAtLeast(1)
            }
            firstTurnRaw.append(chunk)
            val visible = tools.stripToolCallMarkup(firstTurnRaw.toString())
            if (visible.isNotEmpty() && !tools.hasToolCall(firstTurnRaw.toString())) {
                emit(AgentStreamEvent.PartialText(visible, computeStats(startMs, firstTokenMs, chunkCount, sampleProcessRam = false)))
            }
        }

        var rawOutput = tools.unwrapRunAction(firstTurnRaw.toString())
        // Name of the function the model actually called (run_action or a core tool); the native
        // tool response must answer that function.
        var calledFunction = tools.extractToolName(firstTurnRaw.toString()) ?: ""
        val autoSavedMemories = if (incognito) emptyList() else tools.extractAndSaveMemories(rawOutput)

        if (!tools.hasToolCall(rawOutput)) {
            val clean = tools.stripToolCallMarkup(rawOutput)
                .ifBlank {
                    if (autoSavedMemories.isNotEmpty()) "Got it — I've remembered that (${autoSavedMemories.first()})."
                    else "I didn't receive a response from the model for that prompt. Try rephrasing or tapping Regenerate."
                }
            val memSummary = if (autoSavedMemories.isNotEmpty()) "Remembered: ${autoSavedMemories.first()}" else null
            emit(
                AgentStreamEvent.Finished(
                    finalText = clean,
                    actionSummary = memSummary,
                    actionSuccess = true,
                    stats = computeStats(startMs, firstTokenMs, chunkCount, sampleProcessRam = true)
                )
            )
            return@flow
        }

        // On-demand tool discovery: if the model called `search_tools`, return only matching
        // tool schemas into the live KV-cached conversation and let it emit the concrete tool call.
        var detectedTool = tools.extractToolName(rawOutput) ?: "action"
        if (detectedTool in TOOL_DISCOVERY_NAMES) {
            emit(AgentStreamEvent.RunningTool("search_tools"))
            val discoveryResult = tools.executeFromModelOutput(
                rawOutput = rawOutput,
                attachedImage = image,
                rootPowerMode = settings.rootPowerMode
            )
            discoveryResult.summary?.let {
                emit(AgentStreamEvent.ToolCompleted(summary = it, success = discoveryResult.success))
            }
            val selectionPrompt = if (isLocalLiteRt) {
                discoveryResult.resultData.orEmpty()
            } else buildString {
                appendLine("Matching Android tools:")
                appendLine(discoveryResult.resultData.orEmpty())
                append("""Call the best matching tool using ONLY <tool_call>{"tool":"NAME","args":{...}}</tool_call>, or reply directly to the user if no tool is needed.""")
            }
            val toolResponseNameForCall: String? = detectedTool
            val selectionRaw = StringBuilder()
            var selectionFirstTokenMs = 0L
            var selectionTokens = 0
            engine.streamResponse(
                userQuery = selectionPrompt,
                thinkHarder = thinkHarder,
                settings = settings,
                systemInstruction = nativeSystemInstruction,
                conversationKey = localConversationKey,
                nativeTools = nativeTools,
                toolResponseName = if (isLocalLiteRt) toolResponseNameForCall else null
            ).collect { chunk ->
                if (selectionFirstTokenMs == 0L) selectionFirstTokenMs = System.currentTimeMillis()
                selectionTokens += if (isLocalLiteRt) {
                    1
                } else {
                    chunk.split(Regex("\\s+")).count { it.isNotEmpty() }.coerceAtLeast(1)
                }
                selectionRaw.append(chunk)
                val visible = tools.stripToolCallMarkup(selectionRaw.toString())
                if (visible.isNotEmpty() && !tools.hasToolCall(selectionRaw.toString())) {
                    emit(AgentStreamEvent.PartialText(visible, computeStats(startMs, selectionFirstTokenMs, selectionTokens, sampleProcessRam = false)))
                }
            }
            calledFunction = tools.extractToolName(selectionRaw.toString()) ?: calledFunction
            rawOutput = tools.unwrapRunAction(selectionRaw.toString())
            if (!tools.hasToolCall(rawOutput) || tools.extractToolName(rawOutput) in TOOL_DISCOVERY_NAMES) {
                val clean = tools.stripToolCallMarkup(rawOutput)
                    .ifBlank { "I looked up available tools, please try phrasing your request again." }
                emit(
                    AgentStreamEvent.Finished(
                        finalText = clean,
                        actionSummary = discoveryResult.summary,
                        actionSuccess = true,
                        stats = computeStats(startMs, selectionFirstTokenMs.takeIf { it > 0L } ?: firstTokenMs, selectionTokens.coerceAtLeast(chunkCount), sampleProcessRam = true)
                    )
                )
                return@flow
            }
            detectedTool = tools.extractToolName(rawOutput) ?: "action"
        }
        if (detectedTool in DANGEROUS_TOOLS && confirmDangerousTool != null) {
            val friendly = tools.formatFriendlyToolDescription(detectedTool, rawOutput)
            val allowed = confirmDangerousTool(detectedTool, friendly)
            if (!allowed) {
                emit(
                    AgentStreamEvent.Finished(
                        finalText = "Cancelled `$detectedTool` before execution.",
                        actionSummary = "Cancelled: $detectedTool",
                        actionSuccess = false,
                        stats = computeStats(startMs, firstTokenMs, chunkCount, sampleProcessRam = true)
                    )
                )
                return@flow
            }
        }
        emit(AgentStreamEvent.RunningTool(detectedTool))

        var actionResult = tools.executeFromModelOutput(
            rawOutput = rawOutput,
            attachedImage = image,
            rootPowerMode = settings.rootPowerMode
        )

        // Self-healing retry loop: if a tool call fails, feed the error back once so Kairo can course-correct
        if (!actionResult.success) {
            val retryPrompt = if (isLocalLiteRt) {
                org.json.JSONObject()
                    .put("success", false)
                    .put("error", (actionResult.summary ?: actionResult.resultData).orEmpty())
                    .toString()
            } else {
                tools.buildFollowUpPrompt(
                    userMessage = "$userPrompt\n[System: Previous tool `${actionResult.toolName ?: detectedTool}` failed with: ${actionResult.summary ?: actionResult.resultData}. Course-correct with another tool call if possible, or explain clearly.]",
                    toolName = actionResult.toolName ?: detectedTool,
                    toolResult = actionResult.resultData ?: actionResult.summary.orEmpty(),
                    success = false,
                    persona = persona
                )
            }
            val retryRaw = StringBuilder()
            val toolResponseNameForCall: String? = calledFunction.ifBlank { actionResult.toolName ?: detectedTool }
            engine.streamResponse(
                userQuery = retryPrompt,
                thinkHarder = thinkHarder,
                settings = settings,
                systemInstruction = nativeSystemInstruction,
                conversationKey = localConversationKey,
                nativeTools = nativeTools,
                toolResponseName = if (isLocalLiteRt) toolResponseNameForCall else null
            ).collect { chunk -> retryRaw.append(chunk) }
            val retryStr = tools.unwrapRunAction(retryRaw.toString())
            calledFunction = tools.extractToolName(retryRaw.toString()) ?: calledFunction
            if (tools.hasToolCall(retryStr)) {
                val retryTool = tools.extractToolName(retryStr) ?: "action"
                if (retryTool !in DANGEROUS_TOOLS || confirmDangerousTool == null || confirmDangerousTool(retryTool, retryStr.take(240))) {
                    emit(AgentStreamEvent.RunningTool(retryTool))
                    actionResult = tools.executeFromModelOutput(
                        rawOutput = retryStr,
                        attachedImage = image,
                        rootPowerMode = settings.rootPowerMode
                    )
                }
            }
        }
        val summary = actionResult.summary
        if (summary != null) {
            emit(AgentStreamEvent.ToolCompleted(summary = summary, success = actionResult.success))
        }

        val followUpPrompt = if (isLocalLiteRt) {
            org.json.JSONObject()
                .put("success", actionResult.success)
                .put("result", (actionResult.resultData ?: summary).orEmpty())
                .toString()
        } else {
            tools.buildFollowUpPrompt(
                userMessage = userPrompt,
                toolName = actionResult.toolName ?: detectedTool,
                toolResult = actionResult.resultData ?: summary.orEmpty(),
                success = actionResult.success,
                persona = persona
            )
        }

        val secondTurnRaw = StringBuilder()
        var secondTurnFirstTokenMs = 0L
        var secondTurnTokens = 0
        engine.streamResponse(
            userQuery = followUpPrompt,
            thinkHarder = thinkHarder,
            settings = settings,
            systemInstruction = nativeSystemInstruction,
            conversationKey = localConversationKey,
            nativeTools = nativeTools,
            toolResponseName = if (isLocalLiteRt) calledFunction.ifBlank { actionResult.toolName ?: detectedTool } else null
        ).collect { chunk ->
            if (secondTurnFirstTokenMs == 0L) secondTurnFirstTokenMs = System.currentTimeMillis()
            if (firstTokenMs == 0L) firstTokenMs = secondTurnFirstTokenMs
            secondTurnTokens += if (isLocalLiteRt) {
                1
            } else {
                chunk.split(Regex("\\s+")).count { it.isNotEmpty() }.coerceAtLeast(1)
            }
            secondTurnRaw.append(chunk)
            val visible = tools.stripToolCallMarkup(secondTurnRaw.toString())
            if (visible.isNotEmpty()) {
                emit(AgentStreamEvent.PartialText(visible, computeStats(startMs, secondTurnFirstTokenMs, secondTurnTokens, sampleProcessRam = false)))
            }
        }

        // Local models may chain tools (e.g. get_current_time -> run_action(set_alarm)).
        // Keep answering tool calls with native tool responses for a few rounds.
        var lastRaw = secondTurnRaw.toString()
        var chainRounds = 0
        while (isLocalLiteRt && tools.hasToolCall(lastRaw) && chainRounds < MAX_LOCAL_TOOL_ROUNDS) {
            chainRounds++
            val chainCalled = tools.extractToolName(lastRaw) ?: break
            val chainRaw = tools.unwrapRunAction(lastRaw)
            val chainTool = tools.extractToolName(chainRaw) ?: break
            val chainPayload: String = if (
                chainTool in DANGEROUS_TOOLS && confirmDangerousTool != null &&
                !confirmDangerousTool(chainTool, tools.formatFriendlyToolDescription(chainTool, chainRaw))
            ) {
                org.json.JSONObject().put("success", false).put("error", "cancelled by user").toString()
            } else {
                emit(AgentStreamEvent.RunningTool(chainTool))
                val chainResult = tools.executeFromModelOutput(
                    rawOutput = chainRaw,
                    attachedImage = image,
                    rootPowerMode = settings.rootPowerMode
                )
                chainResult.summary?.let { emit(AgentStreamEvent.ToolCompleted(summary = it, success = chainResult.success)) }
                if (chainTool in TOOL_DISCOVERY_NAMES) {
                    chainResult.resultData.orEmpty()
                } else {
                    org.json.JSONObject()
                        .put("success", chainResult.success)
                        .put("result", (chainResult.resultData ?: chainResult.summary).orEmpty())
                        .toString()
                }
            }
            val chainBuf = StringBuilder()
            engine.streamResponse(
                userQuery = chainPayload,
                thinkHarder = thinkHarder,
                settings = settings,
                systemInstruction = nativeSystemInstruction,
                conversationKey = localConversationKey,
                nativeTools = nativeTools,
                toolResponseName = chainCalled
            ).collect { chunk ->
                secondTurnTokens += 1
                chainBuf.append(chunk)
                val visible = tools.stripToolCallMarkup(chainBuf.toString())
                if (visible.isNotEmpty()) {
                    emit(AgentStreamEvent.PartialText(visible, computeStats(startMs, secondTurnFirstTokenMs, secondTurnTokens, sampleProcessRam = false)))
                }
            }
            lastRaw = chainBuf.toString()
        }

        val finalClean = tools.stripToolCallMarkup(lastRaw)
            .ifBlank { tools.stripToolCallMarkup(secondTurnRaw.toString()) }
            .ifBlank { tools.stripToolCallMarkup(rawOutput) }
            .ifBlank { actionResult.resultData?.takeIf { it.isNotBlank() } ?: summary.orEmpty() }
            .ifBlank { "Done." }

        emit(
            AgentStreamEvent.Finished(
                finalText = finalClean,
                actionSummary = summary,
                actionSuccess = actionResult.success,
                stats = computeStats(startMs, secondTurnFirstTokenMs.takeIf { it > 0L } ?: firstTokenMs, secondTurnTokens.coerceAtLeast(chunkCount), sampleProcessRam = true),
                attachedImage = actionResult.attachedBitmap
            )
        )
    }

    private fun computeStats(
        startMs: Long,
        firstTokenMs: Long,
        tokens: Int,
        sampleProcessRam: Boolean = false
    ): NerdStats {
        val now = System.currentTimeMillis()
        val ttft = if (firstTokenMs > 0L) (firstTokenMs - startMs).coerceAtLeast(0L) else 0L
        val decodeMs = if (firstTokenMs > 0L) (now - firstTokenMs).coerceAtLeast(100L) else (now - startMs).coerceAtLeast(100L)
        val decodeSec = decodeMs / 1000f
        if (sampleProcessRam || lastCachedRamMb <= 0L) {
            val pssMb = runCatching { android.os.Debug.getPss() / 1024L }.getOrDefault(0L)
            val rt = Runtime.getRuntime()
            val jvmMb = (rt.totalMemory() - rt.freeMemory()) / (1024L * 1024L)
            lastCachedRamMb = if (pssMb > 0L) pssMb else jvmMb
        }
        return NerdStats(
            tokensPerSec = tokens / decodeSec,
            ttftMs = ttft,
            ramUsedMb = lastCachedRamMb
        )
    }

    @Volatile
    private var lastCachedRamMb: Long = 0L

    private fun classifyIntent(prompt: String, hasScreenText: Boolean): MicroAgentRoute {
        val lower = prompt.lowercase()
        return when {
            lower.containsAny(
                "copied", "clipboard", "earlier", "remember", "forgot",
                "클립보드", "기억", "메모리"
            ) -> MicroAgentRoute.MEMORY_QUERY
            lower.containsAny(
                "summarize", "summary", "tldr", "tl;dr", "catch up", "요약"
            ) || hasScreenText -> MicroAgentRoute.SUMMARIZE
            lower.containsAny(
                "call ", "text ", "open ", "alarm", "timer", "calculate", "python", "weather",
                "search", "time", "flashlight", "volume", "brightness", "battery", "notification",
                "calendar", "note", "spotify", "youtube", "whatsapp", "email", "setting",
                "알람", "타이머", "전화", "문자", "날씨", "검색", "열어", "실행", "손전등",
                "볼륨", "소리", "밝기", "배터리", "알림", "일정", "캘린더", "메모", "계산",
                "몇 시", "현재 시간", "위치", "유튜브", "지도"
            ) -> MicroAgentRoute.TOOL_ACTION
            else -> MicroAgentRoute.GENERAL
        }
    }

    private fun String.containsAny(vararg needles: String): Boolean = needles.any { this.contains(it) }

    private enum class MicroAgentRoute { TOOL_ACTION, SUMMARIZE, MEMORY_QUERY, GENERAL }

    private companion object {
        val TOOL_DISCOVERY_NAMES = setOf("search_tools", "find_tools", "list_tools", "find_tool")
        const val MAX_LOCAL_TOOL_ROUNDS = 3
        val DANGEROUS_TOOLS = setOf(
            "call_person", "dial_phone", "text_person", "send_sms",
            "send_whatsapp", "send_email", "run_shell_command",
            "set_ringer_mode", "forget_memory"
        )
    }
}
