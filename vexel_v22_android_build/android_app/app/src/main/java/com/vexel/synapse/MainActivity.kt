package com.vexel.synapse

import android.annotation.SuppressLint
import android.content.Intent
import android.os.Bundle
import android.provider.Settings
import android.webkit.JavascriptInterface
import android.webkit.WebChromeClient
import android.webkit.WebResourceError
import android.webkit.WebResourceRequest
import android.webkit.WebSettings
import android.webkit.WebView
import android.webkit.WebViewClient
import androidx.appcompat.app.AppCompatActivity
import org.json.JSONObject
import java.util.concurrent.Executors

/**
 * Vexel-Synapse v22 Android MainActivity:
 * - Boots `OnDeviceLlmRuntime` (LiteRT-LM / Termux llama-server OpenAI bridge on 127.0.0.1:8080)
 * - Connects to the local Vexel Multi-Agent Web UI (http://127.0.0.1:7860)
 * - Exposes `window.VexelAndroid` JS Bridge for Accessibility Service control & Android Settings panels
 * - Provides an async native on-device control & LiteRT-LM fallback console if Termux Web UI isn't running yet.
 */
class MainActivity : AppCompatActivity() {
    private lateinit var webView: WebView
    private lateinit var llmRuntime: OnDeviceLlmRuntime
    private val bgExecutor = Executors.newSingleThreadExecutor()
    private var localEndpoint: String = "http://127.0.0.1:7860"

    inner class VexelAndroidJsBridge {
        @JavascriptInterface
        fun isAccessibilityEnabled(): Boolean = VexelAccessibilityService.isConnected()

        @JavascriptInterface
        fun openAccessibilitySettings() {
            runOnUiThread {
                startActivity(Intent(Settings.ACTION_ACCESSIBILITY_SETTINGS))
            }
        }

        @JavascriptInterface
        fun openSettings(target: String): String {
            val svc = VexelAccessibilityService.instance
            if (svc != null) {
                val res = svc.openSettingsPanel(target)
                return JSONObject().put("ok", res.first).put("message", res.second).toString()
            }
            val action = when (target.lowercase()) {
                "wifi", "wi-fi" -> Settings.Panel.ACTION_WIFI
                "volume", "sound" -> Settings.Panel.ACTION_VOLUME
                "bluetooth" -> Settings.ACTION_BLUETOOTH_SETTINGS
                "display", "brightness" -> Settings.ACTION_DISPLAY_SETTINGS
                else -> Settings.ACTION_SETTINGS
            }
            runOnUiThread {
                try {
                    startActivity(Intent(action))
                } catch (_: Exception) {
                    startActivity(Intent(Settings.ACTION_SETTINGS))
                }
            }
            return JSONObject().put("ok", true).put("message", "Opened $action").toString()
        }

        @JavascriptInterface
        fun getRuntimeStatus(): String = llmRuntime.statusJson().toString()

        @JavascriptInterface
        fun chatOnDeviceAsync(prompt: String) {
            bgExecutor.execute {
                val reply = llmRuntime.generateText(prompt)
                val quoted = JSONObject.quote(reply)
                runOnUiThread {
                    if (this@MainActivity::webView.isInitialized) {
                        webView.evaluateJavascript("window.__onVexelReply && window.__onVexelReply($quoted);", null)
                    }
                }
            }
        }

        @JavascriptInterface
        fun retryWebUi() {
            runOnUiThread { webView.loadUrl(localEndpoint) }
        }
    }

    @SuppressLint("SetJavaScriptEnabled")
    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        llmRuntime = OnDeviceLlmRuntime(applicationContext)
        llmRuntime.start()

        webView = WebView(this)
        setContentView(webView)

        webView.settings.apply {
            javaScriptEnabled = true
            domStorageEnabled = true
            cacheMode = WebSettings.LOAD_DEFAULT
        }
        webView.addJavascriptInterface(VexelAndroidJsBridge(), "VexelAndroid")
        webView.webChromeClient = WebChromeClient()
        webView.webViewClient = object : WebViewClient() {
            override fun onReceivedError(
                view: WebView?,
                request: WebResourceRequest?,
                error: WebResourceError?
            ) {
                if (request?.isForMainFrame == true) {
                    loadNativeFallbackConsole()
                }
            }
        }

        localEndpoint = intent.getStringExtra("vexel_url") ?: "http://127.0.0.1:7860"
        webView.loadUrl(localEndpoint)
    }

    private fun loadNativeFallbackConsole() {
        val html = """
            <!doctype html>
            <html><head><meta name="viewport" content="width=device-width,initial-scale=1"/>
            <style>
              body{font-family:sans-serif;background:#0f172a;color:#e2e8f0;padding:18px;margin:0}
              h2{margin:0 0 8px 0;color:#38bdf8}
              .card{background:#1e293b;border-radius:12px;padding:14px;margin:12px 0}
              button{background:#0284c7;color:#fff;border:none;border-radius:8px;padding:10px 14px;margin:4px 4px 4px 0;font-weight:600}
              textarea{width:100%;box-sizing:border-box;background:#0f172a;color:#fff;border:1px solid #334155;border-radius:8px;padding:10px}
              pre{white-space:pre-wrap;background:#020617;padding:10px;border-radius:8px;font-size:13px}
            </style></head><body>
            <h2>Vexel-Synapse v22 Android</h2>
            <div class="card">
              <div id="st">Loading on-device runtime status...</div><br/>
              <button onclick="VexelAndroid.openAccessibilitySettings()">Enable Accessibility Bridge</button>
              <button onclick="VexelAndroid.openSettings('wifi')">Wi-Fi Panel</button>
              <button onclick="VexelAndroid.openSettings('bluetooth')">Bluetooth</button>
              <button onclick="VexelAndroid.openSettings('volume')">Volume Panel</button>
              <button onclick="VexelAndroid.retryWebUi()">Connect Full Web UI (:7860)</button>
            </div>
            <div class="card">
              <strong>Direct On-Device Inference (LiteRT-LM / llama-server)</strong>
              <textarea id="inp" rows="3" placeholder="Ask Vexel on-device..."></textarea><br/>
              <button onclick="ask()">Send On-Device</button>
              <pre id="out">Ready.</pre>
            </div>
            <script>
              window.__onVexelReply = function(txt) {
                document.getElementById('out').textContent = txt;
              };
              function refresh(){
                try {
                  const s = JSON.parse(VexelAndroid.getRuntimeStatus());
                  document.getElementById('st').textContent =
                    'LLM Backend: ' + s.backend + ' | Accessibility Bridge (:7861): ' + (s.accessibility_connected ? 'CONNECTED' : 'NOT ENABLED');
                } catch(e){}
              }
              function ask(){
                const p = document.getElementById('inp').value.trim();
                if(!p) return;
                document.getElementById('out').textContent = 'Generating on-device...';
                VexelAndroid.chatOnDeviceAsync(p);
              }
              refresh(); setInterval(refresh, 2000);
            </script></body></html>
        """.trimIndent()
        webView.loadDataWithBaseURL("http://127.0.0.1/", html, "text/html", "utf-8", null)
    }

    override fun onDestroy() {
        llmRuntime.stop()
        bgExecutor.shutdownNow()
        super.onDestroy()
    }

    @Suppress("DEPRECATION")
    override fun onBackPressed() {
        if (this::webView.isInitialized && webView.canGoBack()) {
            webView.goBack()
        } else {
            super.onBackPressed()
        }
    }
}
