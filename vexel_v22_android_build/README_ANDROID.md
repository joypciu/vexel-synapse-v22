# Vexel-Synapse v22 — Android Mobile Build (Android 12+ / API 31–35)

End-to-end Android release of **Vexel-Synapse v22** with native Accessibility OS control, on-device LiteRT-LM / Termux `llama-server` generative inference, and the full Multi-Agent Continuum engine.

## Architecture (End-to-End Wiring)
1. **`VexelAccessibilityService.kt` (`127.0.0.1:7861`):** Loopback HTTP Accessibility Bridge exposing `/health`, `/tree` (live normalized `AccessibilityNodeInfo` bounding boxes), and `/action` (`ACTION_CLICK`, `ACTION_SET_TEXT`, `GestureDescription` tap/swipe, `performGlobalAction` back/home/recents/notifications/quick_settings, app launch, and Android `Settings.Panel` intents for Wi-Fi, Volume, Bluetooth, and Display).
2. **`OnDeviceLlmRuntime.kt` (`127.0.0.1:8080`):** Loads a `.litertlm` / `.task` model via Google LiteRT-LM (`com.google.ai.edge.litertlm:litertlm-android:0.20.0`) or proxies to Termux `llama-server` (`127.0.0.1:9931`), exposing an OpenAI-compatible `/v1/chat/completions` bus.
3. **`MainActivity.kt`:** Renders the streaming Web UI (`http://127.0.0.1:7860`) with a `window.VexelAndroid` JS Bridge and includes an async native fallback console for one-tap Accessibility setup, Settings panels, and direct on-device chat.
4. **`AndroidOSBridge` (`vexel/os_bridge/android.py`):** Connects directly to `http://127.0.0.1:7861` on-device (no ADB required!) with automatic ADB fallback for PC-tethered testing.

## Quickstart
1. Build & install the APK from `android_app/` in Android Studio (API 31–35).
2. Enable **Settings -> Accessibility -> Vexel-Synapse OS Bridge**.
3. In Termux, run:
   ```bash
   bash start_vexel_android_termux.sh
   ```
4. Open the **Vexel-Synapse v22** app (or Android Chrome at `http://127.0.0.1:7860`).

## Verify Android Build
```bash
python verify_android_build.py
```
