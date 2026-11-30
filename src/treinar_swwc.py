#!/usr/bin/env python3
"""Treina o Llama 3.1 8B com Unsloth (QLoRA) e publica versões por época no Ollama."""

import unsloth  # Deve ser a primeira importação
from unsloth import FastLanguageModel, is_bfloat16_supported

import shutil
import subprocess
from pathlib import Path

from datasets import load_dataset
from transformers import TrainingArguments
from trl import SFTTrainer

# ==============================================================================
# CONFIGURAÇÕES DE TREINO E EXPORTAÇÃO
# ==============================================================================
RAIZ_PROJETO = Path(__file__).resolve().parent.parent

MODELO_BASE = "unsloth/Meta-Llama-3.1-8B-Instruct-bnb-4bit"
NOME_MODELO_OLLAMA = "llama-chines"
TOTAL_EPOCAS = 3
MAX_SEQ_LENGTH = 2048

ARQUIVO_TREINO = str(RAIZ_PROJETO / "outputs" / "treino.jsonl")
ARQUIVO_VALIDACAO = str(RAIZ_PROJETO / "outputs" / "validacao.jsonl")
DIRETORIO_SAIDA = RAIZ_PROJETO / "modelos_treinados"
QUANTIZACAO_GGUF = "q4_k_m"
# ==============================================================================

TEMPLATE_MODELFILE = """FROM {gguf_path}

TEMPLATE \"\"\"{{{{- if .System }}}}<|start_header_id|>system<|end_header_id|>

{{{{ .System }}}}<|eot_id|>{{{{- end }}}}{{{{- range .Messages }}}}<|start_header_id|>{{{{ .Role }}}}<|end_header_id|>

{{{{ .Content }}}}<|eot_id|>{{{{- end }}}}<|start_header_id|>assistant<|end_header_id|>

\"\"\"

PARAMETER stop "<|eot_id|>"
PARAMETER stop "<|end_of_text|>"
PARAMETER temperature 0.2
"""


def exportar_para_ollama(model, tokenizer, pasta_versao: Path, tag_ollama: str) -> None:
    """Exporta o modelo em GGUF, localiza o arquivo gerado e registra no Ollama."""
    pasta_versao.mkdir(parents=True, exist_ok=True)
    print(f"\nExportando GGUF para {pasta_versao}...")

    model.save_pretrained_gguf(
        str(pasta_versao),
        tokenizer,
        quantization_method=QUANTIZACAO_GGUF,
    )

    # Busca o .gguf na pasta da época, na pasta irmã _gguf, no cwd e na raiz
    locais_busca = [
        pasta_versao,
        pasta_versao.parent / f"{pasta_versao.name}_gguf",
        Path.cwd(),
        RAIZ_PROJETO,
    ]

    arquivos_gguf = []
    for local in locais_busca:
        if local.exists():
            arquivos_gguf.extend(local.rglob("*.gguf"))

    if not arquivos_gguf:
        raise FileNotFoundError(
            "Nenhum arquivo .gguf foi gerado pelo Unsloth. "
            "Verifique no log acima se houve erro de compilação do llama.cpp."
        )

    gguf_encontrado = max(arquivos_gguf, key=lambda p: p.stat().st_mtime)
    destino_gguf = (pasta_versao / gguf_encontrado.name).resolve()

    if gguf_encontrado.resolve() != destino_gguf:
        shutil.move(str(gguf_encontrado), str(destino_gguf))

    caminho_modelfile = pasta_versao / "Modelfile"
    caminho_modelfile.write_text(
        TEMPLATE_MODELFILE.format(gguf_path=str(destino_gguf)),
        encoding="utf-8",
    )

    print(f"Registrando modelo no Ollama como '{tag_ollama}'...")
    subprocess.run(
        ["ollama", "create", tag_ollama, "-f", str(caminho_modelfile)],
        check=True,
    )


def main() -> None:
    DIRETORIO_SAIDA.mkdir(parents=True, exist_ok=True)

    model, tokenizer = FastLanguageModel.from_pretrained(
        model_name=MODELO_BASE,
        max_seq_length=MAX_SEQ_LENGTH,
        dtype=None,
        load_in_4bit=True,
    )

    model = FastLanguageModel.get_peft_model(
        model,
        r=16,
        target_modules=[
            "q_proj", "k_proj", "v_proj", "o_proj",
            "gate_proj", "up_proj", "down_proj",
        ],
        lora_alpha=16,
        lora_dropout=0,
        bias="none",
        use_gradient_checkpointing="unsloth",
        random_state=42,
    )

    dataset = load_dataset(
        "json",
        data_files={"train": ARQUIVO_TREINO, "validation": ARQUIVO_VALIDACAO},
    )

    versoes_criadas = []

    for epoca in range(1, TOTAL_EPOCAS + 1):
        print(f"\n==================== INICIANDO ÉPOCA {epoca}/{TOTAL_EPOCAS} ====================")
        pasta_epoca = DIRETORIO_SAIDA / f"epoca_{epoca}"

        trainer = SFTTrainer(
            model=model,
            tokenizer=tokenizer,
            train_dataset=dataset["train"],
            eval_dataset=dataset["validation"],
            dataset_text_field="text",
            max_seq_length=MAX_SEQ_LENGTH,
            dataset_num_proc=2,
            args=TrainingArguments(
                output_dir=str(pasta_epoca / "checkpoints"),
                per_device_train_batch_size=2,
                gradient_accumulation_steps=4,
                warmup_steps=5,
                num_train_epochs=1,
                learning_rate=2e-4,
                fp16=not is_bfloat16_supported(),
                bf16=is_bfloat16_supported(),
                logging_steps=5,
                eval_strategy="epoch",
                save_strategy="no",
                optim="adamw_8bit",
                weight_decay=0.01,
                lr_scheduler_type="linear",
                seed=42 + epoca,
                report_to="none",
            ),
        )

        trainer.train()
        metricas = trainer.evaluate()
        print(f"Loss de validação (Época {epoca}): {metricas.get('eval_loss'):.4f}")

        tag = f"{NOME_MODELO_OLLAMA}:ep{epoca}"
        exportar_para_ollama(model, tokenizer, pasta_epoca, tag)
        versoes_criadas.append(tag)

    catalogo = DIRETORIO_SAIDA / "versoes_ollama.txt"
    catalogo.write_text("\n".join(versoes_criadas) + "\n", encoding="utf-8")
    print(f"\nTreinamento concluído! Versões registradas: {versoes_criadas}")


if __name__ == "__main__":
    main()