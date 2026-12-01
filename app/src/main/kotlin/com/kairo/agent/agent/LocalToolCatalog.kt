package com.kairo.agent.agent

/**
 * On-demand bilingual (EN + KO) catalog of all Kairo Android tools.
 * Instead of prefilling 400+ tokens of tool schemas on every conversation start,
 * local LiteRT-LM models call `search_tools(query)` only when the user asks
 * for device info or an Android action, keeping default TTFT fast (~75-token system prompt).
 */
object LocalToolCatalog {

    data class Entry(
        val name: String,
        val argsSpec: String,
        val description: String,
        val keywords: String
    ) {
        fun formatForPrompt(): String = "- $name: $argsSpec ($description)"
    }

    val entries: List<Entry> = listOf(
        Entry(
            name = "get_device_status",
            argsSpec = "{}",
            description = "phone model, Android OS version, time, battery, network, media volume",
            keywords = "device phone status info model spec android os version battery network wifi volume 폰 기기 휴대폰 스마트폰 핸드폰 정보 스펙 모델명 상태 안드로이드 배터리 네트워크"
        ),
        Entry(
            name = "get_storage_and_memory",
            argsSpec = "{}",
            description = "free/total storage space and RAM usage",
            keywords = "storage memory ram disk space free total 저장공간 용량 램 메모리 폰 정보 스펙"
        ),
        Entry(
            name = "get_current_time",
            argsSpec = "{}",
            description = "exact current local time, date, weekday, timezone",
            keywords = "time date clock today weekday timezone 시간 몇시 몇 시 날짜 오늘 요일 시계"
        ),
        Entry(
            name = "get_current_location",
            argsSpec = "{}",
            description = "current GPS/network city and address",
            keywords = "location gps address city where am i 위치 현재위치 어디 주소"
        ),
        Entry(
            name = "get_weather",
            argsSpec = """{"location":"city or 'current'"}""",
            description = "live weather forecast",
            keywords = "weather forecast temperature rain snow 날씨 기온 비 눈 예보"
        ),
        Entry(
            name = "get_health_summary",
            argsSpec = "{}",
            description = "Health Connect steps, sleep, heart rate summary",
            keywords = "health steps fitness sleep heart rate workout 건강 걸음수 수면 심박수 운동"
        ),
        Entry(
            name = "get_notifications",
            argsSpec = "{}",
            description = "recent unread phone notifications",
            keywords = "notifications unread messages alerts catch up 알림 노티 안읽은 문자 메시지"
        ),
        Entry(
            name = "read_memories",
            argsSpec = "{}",
            description = "read saved personal user memories",
            keywords = "memory memories remember saved facts recall 기억 메모리 저장된 내정보"
        ),
        Entry(
            name = "save_memory",
            argsSpec = """{"fact":"string"}""",
            description = "save a personal fact about the user",
            keywords = "save remember memory store fact 기억해 저장해 메모리"
        ),
        Entry(
            name = "forget_memory",
            argsSpec = """{"query":"string"}""",
            description = "delete saved personal memory",
            keywords = "forget delete remove memory 잊어 삭제 기억 메모리"
        ),
        Entry(
            name = "search_ephemeral_memory",
            argsSpec = """{"query":"string"}""",
            description = "search 7-day local clipboard and screen history",
            keywords = "clipboard copied screen history earlier search ephemeral 클립보드 복사 화면 기록"
        ),
        Entry(
            name = "find_contact",
            argsSpec = """{"name":"string"}""",
            description = "look up phone number/contact by name",
            keywords = "contact phone number lookup address book 연락처 번호 전화번호 찾기"
        ),
        Entry(
            name = "call_person",
            argsSpec = """{"target":"name or phone number"}""",
            description = "place a phone call",
            keywords = "call dial phone ring 전화 걸어 통화"
        ),
        Entry(
            name = "text_person",
            argsSpec = """{"target":"name or phone number","message":"string"}""",
            description = "send an SMS text message",
            keywords = "text sms message send 문자 메시지 보내"
        ),
        Entry(
            name = "send_whatsapp",
            argsSpec = """{"target":"name or phone","message":"string"}""",
            description = "send a WhatsApp message",
            keywords = "whatsapp message chat 왓츠앱 와츠앱 메시지"
        ),
        Entry(
            name = "send_email",
            argsSpec = """{"to":"email","subject":"string","body":"string"}""",
            description = "draft/send an email",
            keywords = "email mail gmail send draft 이메일 메일 보내"
        ),
        Entry(
            name = "send_image_to_person",
            argsSpec = """{"caption":"optional string"}""",
            description = "share the attached image with a person/app",
            keywords = "send share image photo picture 사진 이미지 보내 공유"
        ),
        Entry(
            name = "find_installed_apps",
            argsSpec = """{"query":"string"}""",
            description = "list installed apps matching query",
            keywords = "installed apps list search find 앱 목록 설치된 어플"
        ),
        Entry(
            name = "open_app",
            argsSpec = """{"app_name":"string"}""",
            description = "launch an installed Android app",
            keywords = "open launch start run app 열어 실행 앱 어플 카톡 카카오 인스타그램"
        ),
        Entry(
            name = "open_split_screen",
            argsSpec = """{"app_name":"string","second_app_name":"optional string"}""",
            description = "open app(s) side-by-side in split screen",
            keywords = "split screen multi window side by side 분할화면 멀티윈도우"
        ),
        Entry(
            name = "open_settings",
            argsSpec = """{"setting":"wifi|bluetooth|display|sound|battery|location|health|notifications|general"}""",
            description = "open a specific Android Settings page",
            keywords = "settings wifi bluetooth display sound battery location notifications 설정 와이파이 블루투스 화면 소리 배터리"
        ),
        Entry(
            name = "toggle_flashlight",
            argsSpec = """{"enabled":true}""",
            description = "turn phone flashlight/torch on or off",
            keywords = "flashlight torch light lamp on off 손전등 플래시 라이트 후레쉬 켜 꺼"
        ),
        Entry(
            name = "set_volume",
            argsSpec = """{"stream":"media|ring|alarm","percent":50}""",
            description = "set media, ring, or alarm volume (0-100)",
            keywords = "volume sound audio louder quieter mute 볼륨 소리 음량 크게 작게"
        ),
        Entry(
            name = "set_brightness",
            argsSpec = """{"percent":50}""",
            description = "set screen brightness (0-100)",
            keywords = "brightness screen dim bright display 밝기 화면 밝게 어둡게"
        ),
        Entry(
            name = "set_ringer_mode",
            argsSpec = """{"mode":"normal|vibrate|silent"}""",
            description = "switch ringer between normal, vibrate, silent",
            keywords = "ringer silent vibrate mute mode 무음 진동 벨소리 매너모드"
        ),
        Entry(
            name = "set_alarm",
            argsSpec = """{"hour":7,"minute":0,"label":"optional"}""",
            description = "set an alarm (24-hour format)",
            keywords = "alarm wake up morning 알람 기상 깨워줘 맞춰"
        ),
        Entry(
            name = "set_timer",
            argsSpec = """{"seconds":300,"label":"optional"}""",
            description = "start a countdown timer in seconds",
            keywords = "timer countdown minutes seconds 타이머 카운트다운 분 초"
        ),
        Entry(
            name = "open_clock",
            argsSpec = "{}",
            description = "open the Clock app (alarms, timers, stopwatch)",
            keywords = "clock stopwatch alarm app 시계 스톱워치 알람앱"
        ),
        Entry(
            name = "open_camera",
            argsSpec = "{}",
            description = "open the Camera app",
            keywords = "camera photo selfie picture 카메라 사진 찍어"
        ),
        Entry(
            name = "open_url",
            argsSpec = """{"url":"https://..."}""",
            description = "open a web URL in browser",
            keywords = "url link website browser open 링크 웹사이트 사이트 열어 브라우저"
        ),
        Entry(
            name = "web_search",
            argsSpec = """{"query":"string"}""",
            description = "search the web",
            keywords = "web search google internet lookup 검색 웹 인터넷 찾아줘 구글 네이버"
        ),
        Entry(
            name = "search_youtube",
            argsSpec = """{"query":"string"}""",
            description = "search videos on YouTube",
            keywords = "youtube video search watch 유튜브 영상 검색 동영상"
        ),
        Entry(
            name = "open_spotify",
            argsSpec = """{"query":"optional song/artist"}""",
            description = "open/search music on Spotify",
            keywords = "spotify music song playlist 스포티파이 음악 노래"
        ),
        Entry(
            name = "play_media",
            argsSpec = """{"query":"string"}""",
            description = "play a song, artist, or media query",
            keywords = "play music song media audio 재생 음악 노래 틀어줘"
        ),
        Entry(
            name = "media_control",
            argsSpec = """{"action":"play_pause|next|previous|stop"}""",
            description = "pause, resume, skip, or stop media playback",
            keywords = "pause resume next previous stop track playback 일시정지 다음곡 이전곡 정지 멈춰"
        ),
        Entry(
            name = "open_maps_search",
            argsSpec = """{"query":"string"}""",
            description = "search a place on Maps",
            keywords = "maps place search restaurant nearby 지도 장소 검색 맛집 근처"
        ),
        Entry(
            name = "navigate_to",
            argsSpec = """{"destination":"string"}""",
            description = "start turn-by-turn navigation to a destination",
            keywords = "navigate directions route drive walk 길찾기 네비 내비게이션 가는길"
        ),
        Entry(
            name = "search_play_store",
            argsSpec = """{"query":"string"}""",
            description = "search for apps on Google Play Store",
            keywords = "play store download install app 플레이스토어 스토어 다운로드 설치"
        ),
        Entry(
            name = "create_calendar_event",
            argsSpec = """{"title":"string","description":"optional"}""",
            description = "create a calendar event/schedule",
            keywords = "calendar event schedule meeting appointment 캘린더 일정 스케줄 약속 등록"
        ),
        Entry(
            name = "create_note",
            argsSpec = """{"title":"string","content":"string"}""",
            description = "create or share a quick note",
            keywords = "note memo write save text 메모 노트 적어줘 기록"
        ),
        Entry(
            name = "copy_to_clipboard",
            argsSpec = """{"text":"string"}""",
            description = "copy text to the Android clipboard",
            keywords = "copy clipboard paste 복사 클립보드"
        ),
        Entry(
            name = "share_text",
            argsSpec = """{"text":"string"}""",
            description = "open Android share sheet with text",
            keywords = "share text send app 공유 텍스트"
        ),
        Entry(
            name = "find_local_image",
            argsSpec = """{"query":"filename, folder, or 'latest'"}""",
            description = "find a local photo or screenshot on device",
            keywords = "find photo image screenshot gallery latest 사진 이미지 스크린샷 갤러리 찾아"
        ),
        Entry(
            name = "calculate_or_convert",
            argsSpec = """{"expression":"e.g. '25 c to f' or '123*45'"}""",
            description = "evaluate math or unit conversions",
            keywords = "calculate math convert unit celsius fahrenheit km mile 계산 수학 단위 변환"
        ),
        Entry(
            name = "run_python_script",
            argsSpec = """{"script":"python code"}""",
            description = "run local sandboxed Python calculation/script",
            keywords = "python code script compute calculate 파이썬 코드 실행 계산"
        ),
        Entry(
            name = "translate_text",
            argsSpec = """{"text":"string","target_lang":"e.g. ko, en, ja"}""",
            description = "translate text to another language",
            keywords = "translate translation language 번역 통역 영어로 한국어로"
        )
    )

    /**
     * Tool specs passed natively to LiteRT-LM (ConversationConfig.tools) so they are rendered in the
     * model's trained tool format (LFM3: <tools>...</tools>, <tool_call><function=...>).
     * Verified on host with LFM3-VL-2B: device/time/storage questions call the core tools directly;
     * other actions go search_tools -> run_action(tool, args). Plain chat calls no tool.
     */
    val NATIVE_TOOL_NAMES = listOf("get_device_status", "get_current_time", "get_storage_and_memory", "search_tools", "run_action")

    fun nativeToolSpecs(): List<String> = listOf(
        spec("get_device_status", "Get battery level, charging state, network, phone model and Android version of this phone."),
        spec("get_current_time", "Get the current local date, time, weekday and timezone."),
        spec("get_storage_and_memory", "Get free/total storage and RAM of this phone."),
        spec(
            "search_tools",
            "Search phone actions (alarms, timers, apps, settings, flashlight, calls, messages, contacts, weather, location, notes, memory, ...) and return matching tool names with their parameters.",
            "query" to "keywords describing the action"
        ),
        spec(
            "run_action",
            "Run a phone action found by search_tools.",
            "tool" to "exact tool name returned by search_tools",
            "args" to "JSON object string with that tool's parameters"
        )
    )

    /**
     * Compact tool set for models that prefill one token at a time on the NPU (Gemma 4 E2B DVA-1920 bundle):
     * system + tools = ~160 tokens instead of ~355 (measured with the Gemma 4 chat template + tokenizer).
     */
    fun nativeToolSpecsCompact(): List<String> = listOf(
        spec("device_info", "Battery, network, model, time, storage"),
        spec("find_tool", "Find a phone action tool", "query" to ""),
        spec("run_tool", "Run a found tool", "name" to "", "args" to "JSON")
    )

    private fun spec(name: String, description: String, vararg params: Pair<String, String>): String {
        val props = org.json.JSONObject()
        params.forEach { (k, d) ->
            val prop = org.json.JSONObject().put("type", "string")
            if (d.isNotEmpty()) prop.put("description", d)
            props.put(k, prop)
        }
        val parameters = org.json.JSONObject().put("type", "object").put("properties", props)
        if (params.isNotEmpty()) parameters.put("required", org.json.JSONArray(params.map { it.first }))
        return org.json.JSONObject()
            .put("name", name)
            .put("description", description)
            .put("parameters", parameters)
            .toString()
    }

    private val CORE_FALLBACK_NAMES = listOf(
        "get_device_status",
        "get_storage_and_memory",
        "get_current_time",
        "get_weather",
        "open_app",
        "web_search",
        "set_alarm",
        "toggle_flashlight"
    )

    fun search(
        query: String,
        rootPowerMode: Boolean = false,
        mcpServers: List<String> = emptyList(),
        maxResults: Int = 6
    ): String = buildString {
        searchEntries(query, rootPowerMode, mcpServers, maxResults).forEach { appendLine(it.formatForPrompt()) }
    }.trimEnd()

    /** search_tools result sent back to the model as a native tool response. */
    fun searchAsToolResponse(
        query: String,
        rootPowerMode: Boolean = false,
        mcpServers: List<String> = emptyList(),
        maxResults: Int = 6
    ): String {
        val arr = org.json.JSONArray()
        searchEntries(query, rootPowerMode, mcpServers, maxResults).forEach { e ->
            arr.put(
                org.json.JSONObject()
                    .put("name", e.name)
                    .put("description", e.description)
                    .put("args", e.argsSpec)
            )
        }
        return org.json.JSONObject()
            .put("matching_tools", arr)
            .put("next", "Call run_tool / run_action with the tool name and JSON args, or answer directly if none fits.")
            .toString()
    }

    fun searchEntries(
        query: String,
        rootPowerMode: Boolean = false,
        mcpServers: List<String> = emptyList(),
        maxResults: Int = 6
    ): List<Entry> {
        val allEntries = buildList {
            addAll(entries)
            if (mcpServers.isNotEmpty()) {
                add(
                    Entry(
                        name = "call_mcp_tool",
                        argsSpec = """{"server":"url","tool":"name","args":{}}""",
                        description = "call configured MCP server (${mcpServers.joinToString(", ")})",
                        keywords = "mcp server external remote tool plugin 서버 외부 툴"
                    )
                )
            }
            if (rootPowerMode) {
                add(
                    Entry(
                        name = "run_shell_command",
                        argsSpec = """{"command":"string"}""",
                        description = "execute a shell/root command on device",
                        keywords = "shell command terminal root adb bash 쉘 명령어 터미널 루트"
                    )
                )
            }
        }

        val normalizedQuery = query.trim().lowercase()
        val tokens = normalizedQuery
            .split(Regex("""[\s,;/|._\-()]+"""))
            .map { it.trim() }
            .filter { it.length >= 2 || (it.length == 1 && it[0] in '\uAC00'..'\uD7A3') }
            .distinct()

        val scored = if (tokens.isEmpty() || normalizedQuery == "all" || normalizedQuery == "*") {
            emptyList()
        } else {
            allEntries.mapNotNull { entry ->
                val nameLow = entry.name.lowercase()
                val descLow = entry.description.lowercase()
                val kwLow = entry.keywords.lowercase()
                val kwTokens = kwLow.split(' ').filter { it.isNotEmpty() }
                var score = 0
                if (normalizedQuery == nameLow) score += 20
                for (tok in tokens) {
                    if (nameLow.contains(tok)) score += 8
                    if (descLow.contains(tok)) score += 4
                    if (kwLow.contains(tok)) score += 5
                    // Also handle Korean compound words like "폰정보" matching keyword "폰" or "정보"
                    if (tok.length >= 2 && tok.any { it in '\uAC00'..'\uD7A3' }) {
                        for (kw in kwTokens) {
                            if (kw.length >= 1 && kw.any { it in '\uAC00'..'\uD7A3' } && tok.contains(kw)) {
                                score += 4
                            }
                        }
                    }
                }
                if (score > 0) entry to score else null
            }.sortedByDescending { it.second }.map { it.first }
        }

        val selected = if (scored.isNotEmpty()) {
            scored.take(maxResults)
        } else {
            CORE_FALLBACK_NAMES.mapNotNull { name -> allEntries.find { it.name == name } }.take(maxResults)
        }

        return selected
    }
}
