#!/usr/bin/env python3
"""Extrai texto de um PDF em chinês e compara as respostas das versões treinadas."""

from pathlib import Path
import fitz  # PyMuPDF
import requests

# ==============================================================================
# CONFIGURAÇÕES DE TESTE
# ==============================================================================
CAMINHO_PDF = Path("dados/swwc.pdf")
CATALOGO_VERSOES = Path("modelos_treinados/versoes_ollama.txt")
OLLAMA_URL = "http://localhost:11434/api/chat"
RELATORIO_SAIDA = Path("resultado_avaliacao_pdf.md")

PROMPT_SISTEMA = (
    "Você é um especialista no idioma chinês. Analise, decomponha e responda "
    "estritamente segundo o modelo formal definido."
)
INSTRUCAO_USUARIO = "Analise e responda o conteúdo extraído do documento abaixo:\n\n"
# ==============================================================================


def extrair_texto_pdf(caminho: Path) -> str:
    if not caminho.exists():
        raise FileNotFoundError(f"PDF de teste não encontrado: {caminho}")
    doc = fitz.open(caminho)
    paginas = [pagina.get_text("text") for pagina in doc]
    texto = "\n".join(paginas).strip()
    if not texto:
        raise ValueError("O PDF está vazio ou contém apenas imagens digitalizadas (sem camada de texto).")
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

    if not CATALOGO_VERSOES.exists():
        raise FileNotFoundError(f"Catálogo de versões não encontrado: {CATALOGO_VERSOES}")

    versoes = [
        linha.strip()
        for linha in CATALOGO_VERSOES.read_text(encoding="utf-8").splitlines()
        if linha.strip()
    ]

    linhas_relatorio = [
        "# Comparação de Versões — Teste com PDF\n",
        f"**Arquivo avaliado:** `{CAMINHO_PDF}`\n",
        "## Texto Extraído do PDF\n",
        f"```text\n{texto_pdf}\n```\n",
        "---\n",
    ]

    for modelo in versoes:
        print(f"\nConsultando versão: {modelo}...")
        resposta = consultar_ollama(modelo, texto_pdf)
        print(f"Resposta ({modelo}):\n{resposta}\n")

        linhas_relatorio.append(f"## Modelo: `{modelo}`\n")
        linhas_relatorio.append(f"{resposta}\n")
        linhas_relatorio.append("---\n")

    RELATORIO_SAIDA.write_text("\n".join(linhas_relatorio), encoding="utf-8")
    print(f"Relatório completo salvo em: {RELATORIO_SAIDA}")


if __name__ == "__main__":
    main()