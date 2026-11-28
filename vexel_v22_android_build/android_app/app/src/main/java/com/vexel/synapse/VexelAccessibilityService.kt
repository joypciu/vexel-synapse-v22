package com.vexel.synapse

import android.accessibilityservice.AccessibilityService
import android.accessibilityservice.GestureDescription
import android.content.Intent
import android.graphics.Path
import android.graphics.Rect
import android.os.Build
import android.os.Bundle
import android.provider.Settings
import android.util.DisplayMetrics
import android.view.WindowManager
import android.view.accessibility.AccessibilityEvent
import android.view.accessibility.AccessibilityNodeInfo
import org.json.JSONArray
import org.json.JSONObject
import java.io.BufferedReader
import java.io.InputStreamReader
import java.net.InetAddress
import java.net.ServerSocket
import java.net.Socket
import java.util.concurrent.ExecutorService
import java.util.concurrent.Executors
import java.util.concurrent.atomic.AtomicBoolean

/**
 * On-Device Android Accessibility & Settings Bridge for Vexel-Synapse v22:
 * Exposes a localhost-only HTTP bridge at http://127.0.0.1:7861 so `AndroidOSBridge`
 * (and `MultiAgentOrchestrator`) can inspect the live Accessibility node tree and
 * dispatch ACTION_CLICK, ACTION_SET_TEXT, gestures (tap/swipe), performGlobalAction,
 * app launches, and Android Settings panels without needing ADB.
 */
class VexelAccessibilityService : AccessibilityService() {

    companion object {
        const val BRIDGE_PORT = 7861
        private const val MAX_TREE_DEPTH = 14
        private const val MAX_NODES = 80

        @Volatile
        var instance: VexelAccessibilityService? = null
            private set

        fun isConnected(): Boolean = instance != null
    }

    private val running = AtomicBoolean(false)
    private var serverSocket: ServerSocket? = null
    private var executor: ExecutorService? = null

    override fun onServiceConnected() {
        super.onServiceConnected()
        instance = this
        startLoopbackBridge()
    }

    override fun onUnbind(intent: Intent?): Boolean {
        stopLoopbackBridge()
        instance = null
        return super.onUnbind(intent)
    }

    override fun onDestroy() {
        stopLoopbackBridge()
        instance = null
        super.onDestroy()
    }

    override fun onAccessibilityEvent(event: AccessibilityEvent?) {
        // Lightweight screen-change telemetry hook
    }

    override fun onInterrupt() {}

    private fun getScreenDimensions(): Pair<Int, Int> {
        val wm = getSystemService(WINDOW_SERVICE) as WindowManager
        return if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.R) {
            val bounds = wm.currentWindowMetrics.bounds
            Pair(bounds.width().coerceAtLeast(1), bounds.height().coerceAtLeast(1))
        } else {
            val dm = DisplayMetrics()
            @Suppress("DEPRECATION")
            wm.defaultDisplay.getRealMetrics(dm)
            Pair(dm.widthPixels.coerceAtLeast(1), dm.heightPixels.coerceAtLeast(1))
        }
    }

    fun dumpInteractiveNodesJson(screenW: Int, screenH: Int): String {
        val root = rootInActiveWindow ?: return "[]"
        val out = JSONArray()
        collectNodes(root, out, screenW.coerceAtLeast(1), screenH.coerceAtLeast(1), 0)
        return out.toString()
    }

    private fun dumpTreeEnvelope(): JSONObject {
        val (w, h) = getScreenDimensions()
        val root = rootInActiveWindow
        val nodes = JSONArray()
        var pkg = "android"
        if (root != null) {
            pkg = root.packageName?.toString() ?: "android"
            collectNodes(root, nodes, w, h, 0)
        }
        return JSONObject().apply {
            put("ok", true)
            put("screen_w", w)
            put("screen_h", h)
            put("active_package", pkg)
            put("nodes", nodes)
        }
    }

    private fun collectNodes(node: AccessibilityNodeInfo, out: JSONArray, w: Int, h: Int, depth: Int) {
        if (out.length() >= MAX_NODES || depth > MAX_TREE_DEPTH) return
        val label = (node.text ?: node.contentDescription)?.toString()?.trim().orEmpty()
        val editable = node.isEditable
        if (node.isClickable || editable || label.isNotEmpty()) {
            val rect = Rect()
            node.getBoundsInScreen(rect)
            if (rect.width() > 0 && rect.height() > 0) {
                val cls = node.className?.toString()?.substringAfterLast('.') ?: "View"
                val obj = JSONObject().apply {
                    put("id", node.viewIdResourceName ?: "")
                    put("role", cls)
                    put("label", label.ifEmpty { cls })
                    put("clickable", node.isClickable)
                    put("editable", editable)
                    put("focused", node.isFocused)
                    put("x1", (rect.left.toDouble() / w).coerceIn(0.0, 1.0))
                    put("y1", (rect.top.toDouble() / h).coerceIn(0.0, 1.0))
                    put("x2", (rect.right.toDouble() / w).coerceIn(0.0, 1.0))
                    put("y2", (rect.bottom.toDouble() / h).coerceIn(0.0, 1.0))
                }
                out.put(obj)
            }
        }
        for (i in 0 until node.childCount) {
            if (out.length() >= MAX_NODES) break
            node.getChild(i)?.let { collectNodes(it, out, w, h, depth + 1) }
        }
    }

    private fun findNodeByLabelOrId(root: AccessibilityNodeInfo, target: String, requireEditable: Boolean = false): AccessibilityNodeInfo? {
        val needle = target.trim().lowercase()
        if (needle.isEmpty()) return null
        val queue = ArrayDeque<AccessibilityNodeInfo>()
        queue.add(root)
        var partialMatch: AccessibilityNodeInfo? = null
        var visited = 0
        while (queue.isNotEmpty() && visited < 500) {
            visited++
            val cur = queue.removeFirst()
            val text = (cur.text ?: cur.contentDescription)?.toString()?.trim()?.lowercase().orEmpty()
            val vid = (cur.viewIdResourceName ?: "").lowercase()
            val okEditable = !requireEditable || cur.isEditable
            if (okEditable && (text == needle || vid == needle)) {
                return cur
            }
            if (okEditable && partialMatch == null && (text.contains(needle) || vid.contains(needle))) {
                partialMatch = cur
            }
            for (i in 0 until cur.childCount) {
                cur.getChild(i)?.let { queue.add(it) }
            }
        }
        return partialMatch
    }

    private fun findFocusedOrFirstEditable(root: AccessibilityNodeInfo): AccessibilityNodeInfo? {
        val queue = ArrayDeque<AccessibilityNodeInfo>()
        queue.add(root)
        var firstEditable: AccessibilityNodeInfo? = null
        var visited = 0
        while (queue.isNotEmpty() && visited < 500) {
            visited++
            val cur = queue.removeFirst()
            if (cur.isEditable && cur.isFocused) return cur
            if (cur.isEditable && firstEditable == null) firstEditable = cur
            for (i in 0 until cur.childCount) {
                cur.getChild(i)?.let { queue.add(it) }
            }
        }
        return firstEditable
    }

    fun clickNodeByLabel(targetLabel: String): Boolean {
        val root = rootInActiveWindow ?: return false
        var node = findNodeByLabelOrId(root, targetLabel, requireEditable = false) ?: return false
        var hops = 0
        while (!node.isClickable && node.parent != null && hops < 8) {
            node = node.parent
            hops++
        }
        if (node.isClickable && node.performAction(AccessibilityNodeInfo.ACTION_CLICK)) {
            return true
        }
        val rect = Rect()
        node.getBoundsInScreen(rect)
        return if (rect.width() > 0 && rect.height() > 0) {
            dispatchTap(rect.exactCenterX(), rect.exactCenterY())
        } else {
            false
        }
    }

    fun setTextOnNode(text: String, targetLabel: String? = null): Boolean {
        val root = rootInActiveWindow ?: return false
        val target = if (!targetLabel.isNullOrBlank()) {
            findNodeByLabelOrId(root, targetLabel, requireEditable = true)
                ?: findNodeByLabelOrId(root, targetLabel, requireEditable = false)
        } else {
            findFocusedOrFirstEditable(root)
        } ?: return false

        target.performAction(AccessibilityNodeInfo.ACTION_FOCUS)
        val args = Bundle().apply {
            putCharSequence(AccessibilityNodeInfo.ACTION_ARGUMENT_SET_TEXT_CHARSEQUENCE, text)
        }
        return target.performAction(AccessibilityNodeInfo.ACTION_SET_TEXT, args)
    }

    fun dispatchTap(px: Float, py: Float, durationMs: Long = 50L): Boolean {
        val path = Path().apply { moveTo(px, py) }
        val stroke = GestureDescription.StrokeDescription(path, 0L, durationMs)
        val gesture = GestureDescription.Builder().addStroke(stroke).build()
        return dispatchGesture(gesture, null, null)
    }

    fun dispatchSwipe(x1: Float, y1: Float, x2: Float, y2: Float, durationMs: Long = 300L): Boolean {
        val path = Path().apply {
            moveTo(x1, y1)
            lineTo(x2, y2)
        }
        val stroke = GestureDescription.StrokeDescription(path, 0L, durationMs.coerceIn(50L, 2000L))
        val gesture = GestureDescription.Builder().addStroke(stroke).build()
        return dispatchGesture(gesture, null, null)
    }

    fun performNamedGlobalAction(name: String): Boolean {
        val code = when (name.lowercase()) {
            "back" -> GLOBAL_ACTION_BACK
            "home" -> GLOBAL_ACTION_HOME
            "recents" -> GLOBAL_ACTION_RECENTS
            "notifications" -> GLOBAL_ACTION_NOTIFICATIONS
            "quick_settings" -> GLOBAL_ACTION_QUICK_SETTINGS
            else -> return false
        }
        return performGlobalAction(code)
    }

    fun openSettingsPanel(setting: String): Pair<Boolean, String> {
        val action = when (setting.lowercase()) {
            "wifi", "wi-fi", "internet", "network" -> Settings.Panel.ACTION_WIFI
            "volume", "sound", "audio" -> Settings.Panel.ACTION_VOLUME
            "bluetooth" -> Settings.ACTION_BLUETOOTH_SETTINGS
            "display", "brightness" -> Settings.ACTION_DISPLAY_SETTINGS
            else -> Settings.ACTION_SETTINGS
        }
        return try {
            val intent = Intent(action).apply { addFlags(Intent.FLAG_ACTIVITY_NEW_TASK) }
            startActivity(intent)
            Pair(true, "Opened Android Settings intent: $action")
        } catch (e: Exception) {
            val fallback = Intent(Settings.ACTION_SETTINGS).apply { addFlags(Intent.FLAG_ACTIVITY_NEW_TASK) }
            startActivity(fallback)
            Pair(true, "Opened fallback Android Settings (${e.message})")
        }
    }

    fun openAppPackage(pkg: String): Pair<Boolean, String> {
        val launch = packageManager.getLaunchIntentForPackage(pkg)
            ?: return Pair(false, "App package not found: $pkg")
        launch.addFlags(Intent.FLAG_ACTIVITY_NEW_TASK)
        startActivity(launch)
        return Pair(true, "Launched Android package: $pkg")
    }

    private fun handleActionJson(body: JSONObject): JSONObject {
        val action = body.optString("action", "").lowercase()
        var ok = false
        var msg = "Unsupported action: $action"

        when (action) {
            "click_node" -> {
                val label = body.optString("target_label", "")
                ok = clickNodeByLabel(label)
                if (!ok && body.has("x") && body.has("y")) {
                    ok = dispatchTap(body.optDouble("x").toFloat(), body.optDouble("y").toFloat())
                }
                msg = if (ok) "Clicked node '$label'" else "Node '$label' not found"
            }
            "tap" -> {
                val x = body.optDouble("x", -1.0).toFloat()
                val y = body.optDouble("y", -1.0).toFloat()
                ok = x >= 0f && y >= 0f && dispatchTap(x, y)
                msg = if (ok) "Dispatched tap ($x, $y)" else "Invalid tap coordinates"
            }
            "swipe" -> {
                ok = dispatchSwipe(
                    body.optDouble("x1").toFloat(),
                    body.optDouble("y1").toFloat(),
                    body.optDouble("x2").toFloat(),
                    body.optDouble("y2").toFloat(),
                    body.optLong("duration_ms", 300L),
                )
                msg = if (ok) "Dispatched swipe gesture" else "Swipe gesture failed"
            }
            "set_text" -> {
                val txt = body.optString("text", "")
                val lbl = body.optString("target_label", "").ifBlank { null }
                ok = setTextOnNode(txt, lbl)
                msg = if (ok) "Set text via ACTION_SET_TEXT" else "No editable accessibility node found"
            }
            "global_action" -> {
                val name = body.optString("name", "home")
                ok = performNamedGlobalAction(name)
                msg = if (ok) "Performed global action '$name'" else "Failed global action '$name'"
            }
            "open_settings" -> {
                val setting = body.optString("setting", "main")
                val res = openSettingsPanel(setting)
                ok = res.first
                msg = res.second
            }
            "open_app" -> {
                val pkg = body.optString("package", "")
                val res = openAppPackage(pkg)
                ok = res.first
                msg = res.second
            }
        }
        return JSONObject().apply {
            put("ok", ok)
            put("action", action)
            put("message", msg)
        }
    }

    private fun startLoopbackBridge() {
        if (!running.compareAndSet(false, true)) return
        executor = Executors.newCachedThreadPool()
        executor?.execute {
            try {
                val ss = ServerSocket(BRIDGE_PORT, 16, InetAddress.getByName("127.0.0.1"))
                serverSocket = ss
                while (running.get()) {
                    val client = ss.accept()
                    executor?.execute { handleClient(client) }
                }
            } catch (_: Exception) {
                // Socket closed on shutdown
            }
        }
    }

    private fun stopLoopbackBridge() {
        running.set(false)
        try { serverSocket?.close() } catch (_: Exception) {}
        serverSocket = null
        executor?.shutdownNow()
        executor = null
    }

    private fun handleClient(socket: Socket) {
        socket.use { sock ->
            try {
                sock.soTimeout = 4000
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
                    method == "GET" && path == "/health" -> JSONObject().apply {
                        put("ok", true)
                        put("service", "VexelAccessibilityService")
                        put("port", BRIDGE_PORT)
                    }
                    method == "GET" && path == "/tree" -> dumpTreeEnvelope()
                    method == "POST" && path == "/action" -> {
                        val reqObj = if (bodyStr.isNotBlank()) JSONObject(bodyStr) else JSONObject()
                        handleActionJson(reqObj)
                    }
                    else -> JSONObject().apply {
                        put("ok", false)
                        put("error", "Not found: $method $path")
                    }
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
