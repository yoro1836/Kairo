package com.kairo.agent

import android.Manifest
import android.content.Intent
import android.content.pm.PackageManager
import android.graphics.Bitmap
import android.os.Bundle
import androidx.activity.ComponentActivity
import androidx.activity.SystemBarStyle
import androidx.activity.compose.setContent
import androidx.activity.enableEdgeToEdge
import androidx.activity.result.PickVisualMediaRequest
import androidx.activity.result.contract.ActivityResultContracts
import androidx.compose.runtime.collectAsState
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.setValue
import androidx.core.content.ContextCompat
import androidx.lifecycle.lifecycleScope
import com.kairo.agent.agent.AgentPersona
import com.kairo.agent.agent.AgentRunner
import com.kairo.agent.agent.AgentStreamEvent
import com.kairo.agent.agent.AndroidAgentTools
import com.kairo.agent.agent.NerdStats
import com.kairo.agent.agent.ScreenContextHolder
import com.kairo.agent.data.AgentSettingsStore
import com.kairo.agent.data.ChatHistoryStore
import com.kairo.agent.engine.GemmaAssistantEngine
import com.kairo.agent.engine.ModelAvailability
import com.kairo.agent.ui.overlay.GemmaAssistantSheet
import com.kairo.agent.ui.theme.GemmATheme
import com.kairo.agent.voice.VoiceController
import kotlinx.coroutines.Job
import kotlinx.coroutines.flow.catch
import kotlinx.coroutines.launch

/**
 * Translucent floating agent overlay triggered by ACTION_ASSIST or LaunchOverlayActivity.
 */
class AssistantOverlayActivity : ComponentActivity() {

    override fun attachBaseContext(newBase: android.content.Context) {
        super.attachBaseContext(com.kairo.agent.data.LocaleHelper.wrapContext(newBase))
    }

    private val engine by lazy { GemmaAssistantEngine(this) }
    private val agentTools by lazy { AndroidAgentTools(this) }
    private val agentRunner by lazy { AgentRunner(engine, agentTools) }
    private val chatHistory by lazy { ChatHistoryStore(this) }
    private val settingsStore by lazy { AgentSettingsStore(this) }
    private lateinit var voiceController: VoiceController

    private val conversationHistory = mutableListOf<Pair<String, String>>()
    private var lastPrompt by mutableStateOf<String?>(null)
    private var responseText by mutableStateOf("")
    private var isGenerating by mutableStateOf(false)
    private var statusMessage by mutableStateOf<String?>(null)
    private var actionSummary by mutableStateOf<String?>(null)
    private var actionSuccess by mutableStateOf(true)
    private var attachedImage by mutableStateOf<Bitmap?>(null)
    private var isScreenAttachment by mutableStateOf(false)
    private var selectedPersona by mutableStateOf(AgentPersona.DEFAULT)
    private var nerdStats by mutableStateOf<NerdStats?>(null)
    private var miniMode by mutableStateOf(false)
    private var activeGenerationJob: Job? = null

    private val requestAudioPermission = registerForActivityResult(
        ActivityResultContracts.RequestPermission()
    ) { granted ->
        if (granted) voiceController.toggleListening()
        else statusMessage = "Microphone permission is needed for voice prompts."
    }

    private val pickImageLauncher = registerForActivityResult(
        ActivityResultContracts.PickVisualMedia()
    ) { uri ->
        if (uri != null) {
            val bitmap = ScreenContextHolder.decodeBitmapFromUri(this, uri)
            if (bitmap != null) {
                attachedImage = bitmap
                isScreenAttachment = false
                statusMessage = null
            } else {
                statusMessage = "Could not load selected image."
            }
        }
    }

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        enableEdgeToEdge(
            statusBarStyle = SystemBarStyle.dark(android.graphics.Color.TRANSPARENT),
            navigationBarStyle = SystemBarStyle.dark(android.graphics.Color.TRANSPARENT)
        )
        if (android.os.Build.VERSION.SDK_INT >= android.os.Build.VERSION_CODES.S) {
            window.addFlags(android.view.WindowManager.LayoutParams.FLAG_BLUR_BEHIND)
            window.attributes = window.attributes.apply {
                blurBehindRadius = 52
            }
        }
        val settings = settingsStore.load()
        miniMode = settings.miniModeOverlay
        voiceController = VoiceController(this) { spokenPrompt ->
            submitPrompt(spokenPrompt)
        }
        applyInitialExtras(intent)

        lifecycleScope.launch {
            if (settings.backendMode == com.kairo.agent.data.EngineBackendMode.LITERT_LM) {
                val ready = engine.isLocalLiteRtModelReady(settings.liteRtModelPath)
                statusMessage = if (ready) null else "Select a .litertlm model in Kairo first."
                return@launch
            }
            if (!settings.bypassCompatibility) {
                val localReady = settings.backendMode == com.kairo.agent.data.EngineBackendMode.AUTO &&
                    engine.isLocalLiteRtModelReady(settings.liteRtModelPath)
                when (engine.queryAvailability(settings.aiCoreModelProfile)) {
                    ModelAvailability.AVAILABLE -> {
                        statusMessage = null
                        engine.warmupModel(settings.aiCoreModelProfile)
                    }
                    ModelAvailability.DOWNLOADABLE -> {
                        statusMessage = if (localReady) null else "Gemma 4 is ready to download. Open Kairo to download it first."
                    }
                    ModelAvailability.DOWNLOADING -> {
                        statusMessage = if (localReady) null else "Gemma 4 model is currently downloading via AICore..."
                    }
                    ModelAvailability.UNAVAILABLE, ModelAvailability.CHECKING -> {
                        statusMessage = if (localReady) null else "AICore unavailable. Use LiteRT-LM NPU or Local Endpoint in Kairo."
                    }
                }
            }
        }

        setContent {
            val voiceState by voiceController.state.collectAsState()
            val hasScreenText = !ScreenContextHolder.extractedScreenText.isNullOrBlank() ||
                ScreenContextHolder.capturedScreenshot != null

            GemmATheme(darkTheme = true) {
                GemmaAssistantSheet(
                    responseText = responseText,
                    isGenerating = isGenerating,
                    isListening = voiceState.isListening,
                    rmsDb = voiceState.rmsDb,
                    partialTranscript = voiceState.partialText,
                    ttsEnabled = voiceState.ttsEnabled,
                    statusMessage = voiceState.voiceError ?: statusMessage,
                    actionSummary = actionSummary,
                    actionSuccess = actionSuccess,
                    attachedImage = attachedImage,
                    isScreenAttachment = isScreenAttachment,
                    hasScreenContext = hasScreenText,
                    selectedPersona = selectedPersona,
                    nerdStats = nerdStats,
                    showNerdStats = settingsStore.load().showNerdStats,
                    miniMode = miniMode,
                    onSelectPersona = { selectedPersona = it },
                    onToggleMiniMode = { miniMode = !miniMode },
                    onThinkHarder = {
                        lastPrompt?.let { submitPrompt(it, thinkHarder = true) }
                    },
                    onSend = { submitPrompt(it, thinkHarder = false) },
                    onMicClick = ::handleMicClick,
                    onPickImage = {
                        pickImageLauncher.launch(
                            PickVisualMediaRequest(ActivityResultContracts.PickVisualMedia.ImageOnly)
                        )
                    },
                    onAttachScreen = ::attachCapturedScreen,
                    onClearAttachment = {
                        attachedImage = null
                        isScreenAttachment = false
                    },
                    onToggleTts = { voiceController.setTtsEnabled(!voiceState.ttsEnabled) },
                    onOpenFullscreen = {
                        val turnsToHandoff = buildList {
                            conversationHistory.forEach { (p, r) ->
                                add(com.kairo.agent.data.OverlayHandoffTurn(prompt = p, response = r))
                            }
                            val pendingPrompt = lastPrompt
                            if (!pendingPrompt.isNullOrBlank() && conversationHistory.lastOrNull()?.first != pendingPrompt) {
                                add(
                                    com.kairo.agent.data.OverlayHandoffTurn(
                                        prompt = pendingPrompt,
                                        response = responseText,
                                        actionSummary = actionSummary,
                                        image = attachedImage
                                    )
                                )
                            }
                        }
                        com.kairo.agent.data.OverlayHandoffHolder.setTurns(turnsToHandoff)
                        runCatching {
                            val launch = packageManager.getLaunchIntentForPackage(packageName)
                                ?: Intent(this, MainActivity::class.java)
                            launch.addFlags(Intent.FLAG_ACTIVITY_NEW_TASK or Intent.FLAG_ACTIVITY_SINGLE_TOP)
                            startActivity(launch)
                        }
                        finish()
                    },
                    onDismiss = { finish() }
                )
            }
        }
    }

    override fun onNewIntent(intent: Intent) {
        super.onNewIntent(intent)
        setIntent(intent)
        applyInitialExtras(intent)
    }

    private fun applyInitialExtras(intent: Intent?) {
        val initialResponse = intent?.getStringExtra(EXTRA_INITIAL_RESPONSE)
        val initialAction = intent?.getStringExtra(EXTRA_ACTION_SUMMARY)
        if (!initialResponse.isNullOrBlank()) {
            responseText = initialResponse
            actionSummary = initialAction
            actionSuccess = true
            statusMessage = null
        }
        if (intent?.getBooleanExtra(EXTRA_FROM_ASSIST_SESSION, false) == true) {
            attachCapturedScreen()
        }
        if (intent?.getBooleanExtra(EXTRA_AUTO_LISTEN, false) == true ||
            intent?.getBooleanExtra("start_voice", false) == true
        ) {
            miniMode = false
            handleMicClick()
        }
    }

    private fun attachCapturedScreen() {
        val screenshot = ScreenContextHolder.capturedScreenshot
        val screenText = ScreenContextHolder.extractedScreenText
        if (screenshot != null || !screenText.isNullOrBlank()) {
            attachedImage = screenshot
            isScreenAttachment = true
        }
    }

    private fun handleMicClick() {
        val granted = ContextCompat.checkSelfPermission(this, Manifest.permission.RECORD_AUDIO) == PackageManager.PERMISSION_GRANTED
        if (granted) voiceController.toggleListening()
        else requestAudioPermission.launch(Manifest.permission.RECORD_AUDIO)
    }

    private fun submitPrompt(prompt: String, thinkHarder: Boolean = false) {
        activeGenerationJob?.cancel()
        lastPrompt = prompt
        responseText = ""
        statusMessage = null
        actionSummary = null
        actionSuccess = true
        isGenerating = true
        voiceController.stopSpeaking()

        val imageToSend = attachedImage
        val screenText = if (isScreenAttachment) ScreenContextHolder.extractedScreenText else null
        attachedImage = null
        isScreenAttachment = false
        val currentSettings = settingsStore.load()

        activeGenerationJob = lifecycleScope.launch {
            agentRunner.run(
                userPrompt = prompt,
                image = imageToSend,
                screenText = screenText,
                conversationHistory = conversationHistory.toList(),
                persona = selectedPersona,
                thinkHarder = thinkHarder,
                settings = currentSettings
            )
                .catch { error ->
                    statusMessage = error.localizedMessage ?: "Failed to generate response."
                    isGenerating = false
                }
                .collect { event ->
                    when (event) {
                        is AgentStreamEvent.PartialText -> {
                            responseText = event.text
                            nerdStats = event.stats
                        }
                        is AgentStreamEvent.RunningTool -> {
                            actionSummary = "Running ${event.toolName.replace('_', ' ')}..."
                            actionSuccess = true
                        }
                        is AgentStreamEvent.ToolCompleted -> {
                            actionSummary = event.summary
                            actionSuccess = event.success
                        }
                        is AgentStreamEvent.Finished -> {
                            isGenerating = false
                            responseText = event.finalText
                            nerdStats = event.stats
                            conversationHistory.add(prompt to event.finalText)
                            if (event.actionSummary != null) {
                                actionSummary = event.actionSummary
                                actionSuccess = event.actionSuccess
                            }
                            chatHistory.saveChat(
                                prompt = prompt,
                                response = event.finalText,
                                actionSummary = event.actionSummary
                            )
                            if (event.finalText.isNotEmpty()) {
                                voiceController.speakIfEnabled(event.finalText)
                            }
                        }
                    }
                }
        }
    }

    override fun onDestroy() {
        runCatching { activeGenerationJob?.cancel() }
        runCatching { voiceController.release() }
        runCatching { engine.shutdown() }
        super.onDestroy()
    }

    companion object {
        const val EXTRA_INITIAL_RESPONSE = "extra_initial_response"
        const val EXTRA_ACTION_SUMMARY = "extra_action_summary"
        const val EXTRA_AUTO_LISTEN = "extra_auto_listen"
        const val EXTRA_FROM_ASSIST_SESSION = "extra_from_assist_session"
    }
}
