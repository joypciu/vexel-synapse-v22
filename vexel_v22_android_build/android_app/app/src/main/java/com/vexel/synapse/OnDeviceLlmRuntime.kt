package com.vexel.synapse

import android.content.Context
import org.json.JSONArray
import org.json.JSONObject
import java.io.BufferedReader
import java.io.File
import java.io.InputStreamReader
import java.net.HttpURLConnection
import java.net.InetAddress
import java.net.ServerSocket
import java.net.Socket
import java.net.URL
import java.util.concurrent.ExecutorService
import java.util.concurrent.Executors
import java.util.concurrent.atomic.AtomicBoolean

/**
 * On-Device Generative LLM Runtime for Vexel-Synapse v22 Android:
 * 1. Loads a local LiteRT-LM (`.litertlm` / `.task`) bundle via `com.google.ai.edge.litertlm.Engine`
 *    when present in app files (`filesDir/models/`) or external app files.
 * 2. Otherwise proxies seamlessly to a local Termux `llama-server` (`http://127.0.0.1:9931/v1/chat/completions`).
 * 3. Exposes a unified OpenAI-compatible HTTP endpoint at `http://127.0.0.1:8080/v1/chat/completions`
 *    so both `MainActivity` and the Python `MultiAgentOrchestrator` share one on-device inference bus.
 */
class OnDeviceLlmRuntime(private val context: Context) {

    companion object {
        const val LOCAL_OPENAI_PORT = 8080
        const val TERMUX_LLAMA_URL = "http://127.0.0.1:9931/v1/chat/completions"
    }

    private val running = AtomicBoolean(false)
    private var serverSocket: ServerSocket? = null
    private var executor: ExecutorService? = null

    @Volatile
    var activeBackend: String = "initializing"
        private set

    @Volatile
    var loadedModelPath: String = ""
        private set

    private var litertEngine: Any? = null

    fun start() {
        if (!running.compareAndSet(false, true)) return
        executor = Executors.newCachedThreadPool()
        executor?.execute {
            initializeBackend()
            startOpenAiServer()
        }
    }

    fun stop() {
        running.set(false)
        try { serverSocket?.close() } catch (_: Exception) {}
        serverSocket = null
        try {
            litertEngine?.javaClass?.getMethod("close")?.invoke(litertEngine)
        } catch (_: Exception) {}
        litertEngine = null
        executor?.shutdownNow()
        executor = null
    }

    private fun findLiteRtModelFile(): File? {
        val candidates = listOf(
            File(context.filesDir, "models"),
            File(context.getExternalFilesDir(null), "models"),
        )
        for (dir in candidates) {
            if (dir.exists() && dir.isDirectory) {
                val found = dir.listFiles()?.firstOrNull {
                    it.isFile && (it.name.endsWith(".litertlm") || it.name.endsWith(".task"))
                }
                if (found != null) return found
            }
        }
        return null
    }

    private fun initializeBackend() {
        val modelFile = findLiteRtModelFile()
        if (modelFile != null) {
            try {
                val cfgClass = Class.forName("com.google.ai.edge.litertlm.EngineConfig")
                val backendClass = Class.forName("com.google.ai.edge.litertlm.Backend")
                val preferred = backendClass.enumConstants?.firstOrNull { it.toString().contains("GPU", true) }
                    ?: backendClass.enumConstants?.firstOrNull { it.toString().contains("CPU", true) }
                    ?: backendClass.enumConstants?.first()
                val cfgCtor = cfgClass.constructors.firstOrNull { it.parameterCount >= 2 }
                if (cfgCtor != null && preferred != null) {
                    val args = arrayOfNulls<Any>(cfgCtor.parameterCount)
                    args[0] = modelFile.absolutePath
                    args[1] = preferred
                    val cfg = cfgCtor.newInstance(*args)
                    val engClass = Class.forName("com.google.ai.edge.litertlm.Engine")
                    val engine = engClass.getConstructor(cfgClass).newInstance(cfg)
                    engClass.getMethod("initialize").invoke(engine)
                    litertEngine = engine
                    loadedModelPath = modelFile.absolutePath
                    activeBackend = "litert-lm"
                    return
                }
            } catch (_: Exception) {
                litertEngine = null
            }
        }
        activeBackend = if (isTermuxLlamaHealthy()) "termux-llama-server" else "awaiting-model"
    }

    private fun isTermuxLlamaHealthy(): Boolean {
        return try {
            val conn = (URL("http://127.0.0.1:9931/health").openConnection() as HttpURLConnection).apply {
                connectTimeout = 800
                readTimeout = 800
                requestMethod = "GET"
            }
            val code = conn.responseCode
            conn.disconnect()
            code in 200..299
        } catch (_: Exception) {
            false
        }
    }

    fun generateText(prompt: String): String {
        val eng = litertEngine
        if (eng != null) {
            try {
                val conv = eng.javaClass.getMethod("createConversation").invoke(eng)
                val sendMethod = conv.javaClass.methods.firstOrNull { it.name == "sendMessage" && it.parameterCount == 1 }
                val res = sendMethod?.invoke(conv, prompt)?.toString()
                try { conv.javaClass.getMethod("close").invoke(conv) } catch (_: Exception) {}
                if (!res.isNullOrBlank()) return res
            } catch (e: Exception) {
                return "LiteRT-LM inference error: ${e.message}"
            }
        }
        val reqObj = JSONObject().apply {
            put("model", "vexel-mobile")
            put("messages", JSONArray().put(JSONObject().put("role", "user").put("content", prompt)))
            put("max_tokens", 512)
        }
        val proxied = proxyToTermux(reqObj.toString())
        if (proxied != null) {
            val choices = proxied.optJSONArray("choices")
            if (choices != null && choices.length() > 0) {
                return choices.getJSONObject(0).optJSONObject("message")?.optString("content").orEmpty()
            }
        }
        return "No on-device model active yet. Place a `.litertlm` model in `${File(context.filesDir, "models").absolutePath}` or start `run_termux_llama_server.sh` in Termux."
    }

    private fun proxyToTermux(rawBody: String): JSONObject? {
        return try {
            val conn = (URL(TERMUX_LLAMA_URL).openConnection() as HttpURLConnection).apply {
                connectTimeout = 1500
                readTimeout = 30000
                requestMethod = "POST"
                doOutput = true
                setRequestProperty("Content-Type", "application/json")
            }
            conn.outputStream.use { it.write(rawBody.toByteArray(Charsets.UTF_8)) }
            if (conn.responseCode in 200..299) {
                val txt = conn.inputStream.bufferedReader(Charsets.UTF_8).readText()
                activeBackend = "termux-llama-server"
                conn.disconnect()
                JSONObject(txt)
            } else {
                conn.disconnect()
                null
            }
        } catch (_: Exception) {
            null
        }
    }

    fun statusJson(): JSONObject = JSONObject().apply {
        put("backend", activeBackend)
        put("model_path", loadedModelPath)
        put("endpoint", "http://127.0.0.1:$LOCAL_OPENAI_PORT/v1/chat/completions")
        put("accessibility_connected", VexelAccessibilityService.isConnected())
    }

    private fun startOpenAiServer() {
        try {
            val ss = ServerSocket(LOCAL_OPENAI_PORT, 16, InetAddress.getByName("127.0.0.1"))
            serverSocket = ss
            while (running.get()) {
                val client = ss.accept()
                executor?.execute { handleClient(client) }
            }
        } catch (_: Exception) {
            // Port 8080 already owned by another local llama-server
        }
    }

    private fun handleClient(socket: Socket) {
        socket.use { sock ->
            try {
                sock.soTimeout = 30000
                val reader = BufferedReader(InputStreamReader(sock.getInputStream(), Charsets.UTF_8))
                val reqLine = reader.readLine() ?: return
                val parts = reqLine.split(" ")
                if (parts.size < 2) return
                val method = parts[0].uppercase()
                val path = parts[1].substringBefore("?")

                var contentLen = 0
                while (true) {
                    val line = reader.readLine() ?: break
                    if (line.isEmpty()) break
                    if (line.lowercase().startsWith("content-length:")) {
                        contentLen = line.substringAfter(":").trim().toIntOrNull() ?: 0
                    }
                }
                val bodyStr = if (contentLen > 0) {
                    val buf = CharArray(contentLen)
                    var readTotal = 0
                    while (readTotal < contentLen) {
                        val r = reader.read(buf, readTotal, contentLen - readTotal)
                        if (r <= 0) break
                        readTotal += r
                    }
                    String(buf, 0, readTotal)
                } else ""

                val responseJson: JSONObject = when {
                    method == "GET" && path == "/health" -> JSONObject().put("status", "ok").put("backend", activeBackend)
                    method == "GET" && path == "/v1/models" -> JSONObject().apply {
                        put("object", "list")
                        put("data", JSONArray().put(JSONObject().put("id", "vexel-android-$activeBackend").put("object", "model")))
                    }
                    method == "POST" && path == "/v1/chat/completions" -> {
                        val proxied = if (litertEngine == null) proxyToTermux(bodyStr) else null
                        if (proxied != null) {
                            proxied
                        } else {
                            val reqObj = if (bodyStr.isNotBlank()) JSONObject(bodyStr) else JSONObject()
                            val msgs = reqObj.optJSONArray("messages")
                            val prompt = buildString {
                                if (msgs != null) {
                                    for (i in 0 until msgs.length()) {
                                        val m = msgs.getJSONObject(i)
                                        append(m.optString("role", "user")).append(": ").append(m.optString("content", "")).append("\n")
                                    }
                                }
                            }.trim()
                            val reply = generateText(prompt)
                            JSONObject().apply {
                                put("id", "chatcmpl-android-${System.currentTimeMillis()}")
                                put("object", "chat.completion")
                                put("model", "vexel-android-$activeBackend")
                                put(
                                    "choices",
                                    JSONArray().put(
                                        JSONObject().apply {
                                            put("index", 0)
                                            put("message", JSONObject().put("role", "assistant").put("content", reply))
                                            put("finish_reason", "stop")
                                        }
                                    ),
                                )
                            }
                        }
                    }
                    else -> JSONObject().put("error", "Not found")
                }

                val payload = responseJson.toString().toByteArray(Charsets.UTF_8)
                val hdr = "HTTP/1.1 200 OK\r\nAccess-Control-Allow-Origin: *\r\nContent-Type: application/json; charset=utf-8\r\nContent-Length: ${payload.size}\r\nConnection: close\r\n\r\n"
                sock.getOutputStream().write(hdr.toByteArray(Charsets.UTF_8))
                sock.getOutputStream().write(payload)
                sock.getOutputStream().flush()
            } catch (_: Exception) {
            }
        }
    }
}
