#!/usr/bin/env python3
"""Lê um único arquivo XLS com múltiplas colunas e gera datasets JSONL para o Llama 3.1."""

from pathlib import Path
import pandas as pd

RAIZ_PROJETO = Path(__file__).resolve().parent.parent

ARQUIVO_XLS = RAIZ_PROJETO / "dados" / "swwc.xlsx"
SAIDA_TREINO = RAIZ_PROJETO / "outputs" / "treino.jsonl"
SAIDA_VALIDACAO = RAIZ_PROJETO / "outputs" / "validacao.jsonl"

# ==============================================================================
# CONFIGURAÇÕES (Ajuste o caminho do arquivo, as colunas e o prompt formal)
# ==============================================================================

# Liste aqui todas as colunas que compõem a pergunta/entrada do modelo
COLUNAS_ENTRADA = [
    "palavra",
    "frequencia",
    "swwc_bnf",
    "tipo_operador",
    "lexicalizado(y/n)",
    "confiabilidade",
    "observacoes",
]

# Liste aqui todas as colunas que compõem a resposta estruturada do modelo formal
COLUNAS_SAIDA = [
    "interpretacao_semantica",
]

PROMPT_SISTEMA = (
    "Você é um especialista no idioma chinês. Analise, decomponha e responda "
    "estritamente segundo o modelo formal definido."
)

PROPORCAO_VALIDACAO = 0.10
SEED = 42
# ==============================================================================


def formatar_bloco_colunas(row: pd.Series, colunas: list[str]) -> str:
    """Agrupa múltiplas colunas no formato 'Coluna: valor', ignorando células vazias."""
    linhas = [
        f"{col}: {str(row[col]).strip()}"
        for col in colunas
        if str(row[col]).strip() != ""
    ]
    return "\n".join(linhas)


def formatar_llama3(entrada: str, saida: str) -> str:
    """Formata o par entrada/saída no template nativo do Llama 3.1 Instruct."""
    return (
        "<|begin_of_text|><|start_header_id|>system<|end_header_id|>\n\n"
        f"{PROMPT_SISTEMA}<|eot_id|>"
        "<|start_header_id|>user<|end_header_id|>\n\n"
        f"{entrada}<|eot_id|>"
        "<|start_header_id|>assistant<|end_header_id|>\n\n"
        f"{saida}<|eot_id|>"
    )


def carregar_planilha(caminho: Path) -> pd.DataFrame:
    if not caminho.exists():
        raise FileNotFoundError(f"Arquivo não encontrado: {caminho}")

    df = pd.read_excel(caminho)
    todas_colunas = COLUNAS_ENTRADA + COLUNAS_SAIDA

    faltantes = [col for col in todas_colunas if col not in df.columns]
    if faltantes:
        raise ValueError(
            f"Colunas não encontradas em {caminho}: {faltantes}\n"
            f"Colunas disponíveis na planilha: {list(df.columns)}"
        )

    return df[todas_colunas].dropna(subset=["palavra", "interpretacao_semantica"]).fillna("")


def main() -> None:
    df = carregar_planilha(ARQUIVO_XLS)

    df["text"] = df.apply(
        lambda row: formatar_llama3(
            entrada=formatar_bloco_colunas(row, COLUNAS_ENTRADA),
            saida=formatar_bloco_colunas(row, COLUNAS_SAIDA),
        ),
        axis=1,
    )

    df_embaralhado = df[["text"]].sample(frac=1.0, random_state=SEED).reset_index(drop=True)
    corte_val = max(1, int(len(df_embaralhado) * PROPORCAO_VALIDACAO))

    df_val = df_embaralhado.iloc[:corte_val]
    df_treino = df_embaralhado.iloc[corte_val:]

    SAIDA_TREINO.parent.mkdir(parents=True, exist_ok=True)
    df_treino.to_json(SAIDA_TREINO, orient="records", lines=True, force_ascii=False)
    df_val.to_json(SAIDA_VALIDACAO, orient="records", lines=True, force_ascii=False)

    print(f"Total de registros válidos: {len(df_embaralhado)}")
    print(f"Treino salvo em: {SAIDA_TREINO} ({len(df_treino)} exemplos)")
    print(f"Validação salva em: {SAIDA_VALIDACAO} ({len(df_val)} exemplos)")
    print("\n--- Exemplo do primeiro registro formatado ---")
    print(df_treino.iloc[0]["text"])


if __name__ == "__main__":
    main()