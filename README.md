# llama_to_chinese_ms
Llama to Chinese - Modelo Simplificado

projeto_chines_llama/
├── dados/
│   ├── arquivo1.xls
│   ├── arquivo2.xls
│   └── teste.pdf
├── 01_preparar_dados.py   # Lê os 2 XLS e gera o JSONL com o modelo formal
├── 02_treinar.py          # Treina o Llama 3.1 8B (QLoRA) e exporta versões no Ollama
├── 03_testar_pdf.py       # Extrai o PDF e compara as respostas das versões
└── executar.sh            # Roda as 3 etapas em sequência
