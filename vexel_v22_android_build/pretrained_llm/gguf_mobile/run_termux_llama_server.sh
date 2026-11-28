#!/data/data/com.termux/files/usr/bin/bash
# Run Vexel-Synapse v22 GGUF natively on Android via Termux llama-server
set -euo pipefail
llama-server \
  --model ./vexel_q4_0.gguf \
  --mmproj ./mmproj_f16.gguf \
  --lora ./sidecar_loras/lora_gui_grounder.gguf \
  --ctx-size 32768 --cache-type-k q8_0 --cache-type-v q8_0 --jinja --host 127.0.0.1 --port 9931
