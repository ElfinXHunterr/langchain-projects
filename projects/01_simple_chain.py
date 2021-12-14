"""
01 - Simple Chain dengan LangChain
Dasar-dasar membuat chain: PromptTemplate + LLM + OutputParser.
"""

import os
from dotenv import load_dotenv
from langchain_openai import ChatOpenAI
from langchain.prompts import ChatPromptTemplate, PromptTemplate
from langchain.schema.output_parser import StrOutputParser
from langchain.schema.runnable import RunnablePassthrough

load_dotenv()
llm = ChatOpenAI(model=os.getenv("OPENAI_MODEL", "gpt-4"), temperature=0.7)


# Chain 1: Simple translate chain
translate_prompt = ChatPromptTemplate.from_messages([
    ("system", "Kamu adalah penerjemah profesional {from_lang} ke {to_lang}."),
    ("human", "{text}"),
])
translate_chain = translate_prompt | llm | StrOutputParser()

# Chain 2: Summarize chain
summarize_prompt = ChatPromptTemplate.from_messages([
    ("system", "Rangkum teks berikut dalam {jumlah_kalimat} kalimat."),
    ("human", "{text}"),
])
summarize_chain = summarize_prompt | llm | StrOutputParser()

# Chain 3: Sequential chain (translate → summarize)
def translate_then_summarize(text: str, from_lang: str = "Indonesia", to_lang: str = "Inggris") -> dict:
    translated = translate_chain.invoke({"from_lang": from_lang, "to_lang": to_lang, "text": text})
    summary = summarize_chain.invoke({"jumlah_kalimat": "2", "text": translated})
    return {"original": text, "translated": translated, "summary": summary}


# Chain 4: Parallel chain
from langchain.schema.runnable import RunnableParallel

parallel_chain = RunnableParallel(
    sentimen=ChatPromptTemplate.from_template("Apa sentimen teks ini? (POSITIF/NEGATIF/NETRAL)\n{text}") | llm | StrOutputParser(),
    bahasa=ChatPromptTemplate.from_template("Bahasa apa yang digunakan dalam teks ini?\n{text}") | llm | StrOutputParser(),
    topik=ChatPromptTemplate.from_template("Apa topik utama teks ini?\n{text}") | llm | StrOutputParser(),
)


if __name__ == "__main__":
    print("=== Simple Translate Chain ===")
    result = translate_chain.invoke({
        "from_lang": "Indonesia", "to_lang": "Inggris",
        "text": "Kecerdasan buatan sedang berkembang sangat pesat."
    })
    print(f"Hasil: {result}")

    print("\n=== Sequential Chain ===")
    teks_panjang = """
    Python adalah bahasa pemrograman yang sangat populer di dunia data science dan kecerdasan buatan.
    Bahasa ini dikenal karena sintaksnya yang bersih dan mudah dipelajari oleh pemula.
    Komunitas Python yang besar menyediakan ribuan library yang memudahkan pengembangan aplikasi.
    """
    result = translate_then_summarize(teks_panjang.strip())
    print(f"Terjemahan: {result['translated'][:100]}...")
    print(f"Ringkasan: {result['summary']}")

    print("\n=== Parallel Chain ===")
    teks = "Aplikasi ini sangat membantu pekerjaan sehari-hari dan sangat mudah digunakan!"
    result = parallel_chain.invoke({"text": teks})
    for k, v in result.items():
        print(f"  {k}: {v}")
