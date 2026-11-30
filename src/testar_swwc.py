#!/usr/bin/env python3
"""Extrai texto de um PDF em chinês e compara o modelo puro com as versões treinadas."""

import subprocess
from pathlib import Path
import fitz  # PyMuPDF
import requests

# ==============================================================================
# CONFIGURAÇÕES DE TESTE
# ==============================================================================
RAIZ_PROJETO = Path(__file__).resolve().parent.parent

CAMINHO_PDF = RAIZ_PROJETO / "dados" / "swwc_teste.pdf"
CATALOGO_VERSOES = RAIZ_PROJETO / "modelos_treinados" / "versoes_ollama.txt"
RELATORIO_SAIDA = RAIZ_PROJETO / "resultado_avaliacao_pdf.md"

OLLAMA_URL = "http://localhost:11434/api/chat"
MODELO_PURO = "llama3.1:8b"  # Baseline oficial sem fine-tuning

PROMPT_SISTEMA = (
    "Você é um especialista no idioma chinês. Analise, decomponha e responda "
    "estritamente segundo o modelo formal definido."
)
INSTRUCAO_USUARIO = "Analise e responda o conteúdo extraído do documento abaixo:\n\n"
# ==============================================================================


def garantir_modelo_puro(modelo: str) -> None:
    """Baixa o modelo base no Ollama caso ainda não esteja disponível localmente."""
    resultado = subprocess.run(["ollama", "list"], capture_output=True, text=True, check=True)
    if modelo not in resultado.stdout:
        print(f"Baixando modelo puro '{modelo}' no Ollama (primeira execução)...")
        subprocess.run(["ollama", "pull", modelo], check=True)


def extrair_texto_pdf(caminho: Path) -> str:
    if not caminho.exists():
        raise FileNotFoundError(f"PDF de teste não encontrado: {caminho}")
    doc = pymupdf.open(caminho)
    paginas = [pagina.get_text("text") for pagina in doc]
    texto = "\n".join(paginas).strip()
    if not texto:
        raise ValueError("O PDF está vazio ou contém apenas imagens digitalizadas.")
    return texto


def consultar_ollama(modelo: str, texto_pdf: str) -> str:
    payload = {
        "model": modelo,
        "messages": [
            {"role": "system", "content": PROMPT_SISTEMA},
            {"role": "user", "content": f"{INSTRUCAO_USUARIO}{texto_pdf}"},
        ],
        "stream": False,
        "options": {"temperature": 0.2},
    }
    try:
        resp = requests.post(OLLAMA_URL, json=payload, timeout=300)
        resp.raise_for_status()
        return resp.json()["message"]["content"].strip()
    except requests.RequestException as exc:
        return f"[ERRO AO CONSULTAR O MODELO '{modelo}']: {exc}"


def main() -> None:
    texto_pdf = extrair_texto_pdf(CAMINHO_PDF)
    print(f"Texto extraído de '{CAMINHO_PDF}' ({len(texto_pdf)} caracteres):\n{'-'*50}")
    print(texto_pdf[:500] + ("..." if len(texto_pdf) > 500 else ""))
    print("-" * 50)

    # 1. Garante que o modelo puro esteja disponível
    garantir_modelo_puro(MODELO_PURO)

    # 2. Carrega as versões treinadas
    if not CATALOGO_VERSOES.exists():
        raise FileNotFoundError(f"Catálogo de versões não encontrado: {CATALOGO_VERSOES}")

    versoes_treinadas = [
        linha.strip()
        for linha in CATALOGO_VERSOES.read_text(encoding="utf-8").splitlines()
        if linha.strip()
    ]

    # Monta a fila: primeiro o modelo puro, depois os modelos treinados
    fila_avaliacao = [(MODELO_PURO, "Modelo Puro (Baseline — Sem Treino)")] + [
        (versao, f"Modelo Treinado ({versao})") for versao in versoes_treinadas
    ]

    linhas_relatorio = [
        "# Comparação: Modelo Puro vs. Modelos Treinados\n",
        f"**Arquivo avaliado:** `{CAMINHO_PDF.name}`\n",
        "## Texto Extraído do PDF\n",
        f"```text\n{texto_pdf}\n```\n",
        "---\n",
    ]

    for modelo_tag, rotulo in fila_avaliacao:
        print(f"\nConsultando: {rotulo} [{modelo_tag}]...")
        resposta = consultar_ollama(modelo_tag, texto_pdf)
        print(f"Resposta ({modelo_tag}):\n{resposta}\n")

        linhas_relatorio.append(f"## {rotulo}\n")
        linhas_relatorio.append(f"{resposta}\n")
        linhas_relatorio.append("---\n")

    RELATORIO_SAIDA.write_text("\n".join(linhas_relatorio), encoding="utf-8")
    print(f"Relatório comparativo salvo em: {RELATORIO_SAIDA}")


if __name__ == "__main__":
    main()