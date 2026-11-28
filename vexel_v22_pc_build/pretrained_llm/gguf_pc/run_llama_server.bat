@echo off
REM Run Vexel-Synapse v22 GGUF on Windows PC via llama.cpp v1.0.0+ llama-server
llama-server.exe ^
  --model .\vexel_q4_0.gguf ^
  --mmproj .\mmproj_f16.gguf ^
  --lora .\sidecar_loras\lora_gui_grounder.gguf ^
  --ctx-size 131072 --cache-type-k q8_0 --cache-type-v q8_0 --jinja --port 9931
