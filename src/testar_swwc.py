import shutil

def exportar_para_ollama(model, tokenizer, pasta_versao: Path, tag_ollama: str) -> None:
    """Exporta o modelo em GGUF, localiza o arquivo gerado e registra no Ollama."""
    pasta_versao.mkdir(parents=True, exist_ok=True)
    print(f"\nExportando GGUF para {pasta_versao}...")

    model.save_pretrained_gguf(
        str(pasta_versao),
        tokenizer,
        quantization_method=QUANTIZACAO_GGUF,
    )

    # O Unsloth pode salvar dentro de pasta_versao, em pasta_versao_gguf ou no diretório atual
    locais_busca = [
        pasta_versao,
        pasta_versao.parent / f"{pasta_versao.name}_gguf",
        Path.cwd(),
        RAIZ_PROJETO,
    ]

    arquivos_gguf = []
    for local in locais_busca:
        if local.exists():
            arquivos_gguf.extend(local.glob("*.gguf"))

    if not arquivos_gguf:
        raise FileNotFoundError(
            f"Nenhum arquivo .gguf encontrado após conversão. "
            f"Verifique se o llama.cpp compilou corretamente no log acima."
        )

    # Pega o .gguf mais recente e garante que ele fique dentro de pasta_versao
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