#!/usr/bin/env bash

if ! pgrep -x "ollama" > /dev/null; then
    ollama serve > /tmp/ollama.log 2>&1 &
    sleep 5
fi
set -euo pipefail

echo "=== [1/3] Preparando dados a partir do arquivo XLS ==="
python3 preparar_dados_swwc.py

echo "=== [2/3] Treinando Llama 3.1 8B (QLoRA) e exportando versões para o Ollama ==="
python3 treinar_swwc.py

echo "=== [3/3] Testando versões treinadas com o arquivo PDF ==="
python3 testar_swwc.py

echo "=== Pipeline finalizado! Verifique o arquivo resultado_avaliacao_pdf.md ==="