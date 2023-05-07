"""
03 - Document Q&A Chain
LangChain chain untuk menjawab pertanyaan berdasarkan dokumen.
"""

import os
from dotenv import load_dotenv
from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from langchain.prompts import ChatPromptTemplate
from langchain.schema.output_parser import StrOutputParser
from langchain.schema.runnable import RunnablePassthrough
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain.schema import Document

load_dotenv()
llm = ChatOpenAI(model=os.getenv("OPENAI_MODEL", "gpt-4"), temperature=0)
embeddings = OpenAIEmbeddings()

# RAG prompt
RAG_PROMPT = ChatPromptTemplate.from_messages([
    ("system", """Jawab pertanyaan berdasarkan konteks berikut saja.
Jika tidak ada dalam konteks, katakan "Informasi tidak ditemukan dalam dokumen."

Konteks:
{context}"""),
    ("human", "{question}"),
])


def format_docs(docs: list) -> str:
    return "\n\n".join(doc.page_content for doc in docs)


class SimpleDocumentChain:
    """Document Q&A tanpa vector store (untuk demo)."""

    def __init__(self):
        self.documents = []
        self.splitter = RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=50)

    def add_text(self, text: str, source: str = ""):
        chunks = self.splitter.split_text(text)
        for chunk in chunks:
            self.documents.append(Document(page_content=chunk, metadata={"source": source}))
        print(f"Ditambahkan {len(chunks)} chunks dari '{source}'")

    def _simple_retrieve(self, query: str, k: int = 3) -> list:
        query_lower = query.lower()
        scored = []
        for doc in self.documents:
            words = query_lower.split()
            score = sum(1 for w in words if w in doc.page_content.lower())
            scored.append((score, doc))
        scored.sort(reverse=True)
        return [doc for _, doc in scored[:k]]

    def ask(self, pertanyaan: str) -> str:
        relevant_docs = self._simple_retrieve(pertanyaan)
        context = format_docs(relevant_docs)
        chain = RAG_PROMPT | llm | StrOutputParser()
        return chain.invoke({"context": context, "question": pertanyaan})


TEKS_PERUSAHAAN = """
PT TechIndo adalah perusahaan teknologi yang didirikan pada 2015 di Jakarta.
Perusahaan ini bergerak di bidang pengembangan software dan konsultasi IT.
Produk unggulan kami adalah SalesMax (CRM), HRPro (HR Management), dan FinTrack (Finance).
Kami memiliki lebih dari 500 klien di seluruh Indonesia dan 150 karyawan.
Kantor pusat di Sudirman, Jakarta, dengan cabang di Surabaya, Bandung, dan Medan.
Jam operasional: Senin-Jumat 08.00-17.00 WIB. Support 24/7 tersedia untuk klien premium.
Untuk informasi lebih lanjut, hubungi info@techindonesia.co.id atau 021-5555-9999.
"""


if __name__ == "__main__":
    chain = SimpleDocumentChain()
    chain.add_text(TEKS_PERUSAHAAN, "Company Profile")

    pertanyaan = [
        "Kapan PT TechIndo didirikan?",
        "Produk apa saja yang ditawarkan?",
        "Berapa banyak karyawan perusahaan?",
        "Bagaimana cara menghubungi support?",
        "Apakah ada cabang di Bali?",
    ]

    print()
    for p in pertanyaan:
        print(f"Q: {p}")
        a = chain.ask(p)
        print(f"A: {a}\n")
