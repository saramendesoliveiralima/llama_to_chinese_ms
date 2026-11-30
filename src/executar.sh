#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")/.."

# 1. Instala o Ollama automaticamente se não estiver instalado no ambiente
if ! command -v ollama &> /dev/null; then
    echo "=== Instalando Ollama ==="
    apt-get update && apt-get install -y zstd
    curl -fsSL https://ollama.com/install.sh | sh
fi

# 2. Garante que o servidor do Ollama esteja rodando em segundo plano
if ! pgrep -x "ollama" > /dev/null; then
    echo "=== Iniciando servidor Ollama ==="
    ollama serve > /tmp/ollama.log 2>&1 &
    sleep 5
fi

echo "=== [1/3] Preparando dados a partir do arquivo XLS ==="
python3 src/preparar_dados_swwc.py

echo "=== [2/3] Treinando Llama 3.1 8B (QLoRA) e exportando versões para o Ollama ==="
python3 src/treinar_swwc.py

echo "=== [3/3] Testando versões treinadas com o arquivo PDF ==="
python3 src/testar_swwc.py

echo "=== Pipeline finalizado! Verifique o arquivo resultado_avaliacao_pdf.md ==="