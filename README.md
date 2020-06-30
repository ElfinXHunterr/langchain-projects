# LangChain Projects

Kumpulan project menggunakan LangChain framework untuk membangun aplikasi LLM.

## Projects

| File | Topik |
|------|-------|
| `projects/01_simple_chain.py` | Basic LangChain Chain |
| `projects/02_conversation_chain.py` | Conversation dengan Memory |
| `projects/03_document_chain.py` | Document Q&A Chain |
| `projects/04_langchain_agent.py` | LangChain Agent dengan Tools |
| `projects/05_lcel_pipeline.py` | LangChain Expression Language (LCEL) |

## Instalasi

```bash
pip install -r requirements.txt
```

## Konsep LangChain

- **Chain**: Rangkaian komponen (prompt → model → output parser)
- **Agent**: LLM yang memilih dan menggunakan tools secara otomatis
- **Memory**: Penyimpanan riwayat percakapan
- **LCEL**: Cara modern mendefinisikan pipeline dengan operator `|`
