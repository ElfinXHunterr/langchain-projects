"""
05 - LangChain Expression Language (LCEL)
Cara modern mendefinisikan pipeline LLM dengan operator pipe (|).
"""

import os
from dotenv import load_dotenv
from langchain_openai import ChatOpenAI
from langchain.prompts import ChatPromptTemplate
from langchain.schema.output_parser import StrOutputParser, JsonOutputParser
from langchain.schema.runnable import RunnablePassthrough, RunnableLambda, RunnableParallel
from langchain.schema.runnable.config import RunnableConfig

load_dotenv()
llm = ChatOpenAI(model=os.getenv("OPENAI_MODEL", "gpt-4"), temperature=0.7)


# Pipeline 1: Branching berdasarkan input
def route_by_language(text: str) -> str:
    """Deteksi bahasa dari teks."""
    response = (
        ChatPromptTemplate.from_template("Deteksi bahasa teks ini, jawab hanya dengan nama bahasa: {text}")
        | llm
        | StrOutputParser()
    ).invoke({"text": text})
    return response.strip().lower()


# Pipeline 2: Content moderation pipeline
moderation_chain = (
    ChatPromptTemplate.from_messages([
        ("system", "Cek apakah teks mengandung konten berbahaya/ofensif. Jawab JSON: {\"aman\": true/false, \"alasan\": \"...\"}"),
        ("human", "{text}"),
    ])
    | llm
    | StrOutputParser()
)

# Pipeline 3: Multi-step content pipeline
content_pipeline = RunnableParallel(
    draft=ChatPromptTemplate.from_template("Tulis draft artikel pendek tentang: {topic}") | llm | StrOutputParser(),
    outline=ChatPromptTemplate.from_template("Buat outline 5 poin untuk artikel tentang: {topic}") | llm | StrOutputParser(),
    keywords=ChatPromptTemplate.from_template("Sebutkan 5 kata kunci SEO untuk artikel tentang: {topic}") | llm | StrOutputParser(),
)

# Pipeline 4: Streaming pipeline
def streaming_example(prompt_text: str):
    chain = (
        ChatPromptTemplate.from_template("{text}")
        | llm
        | StrOutputParser()
    )
    print("Streaming output:")
    for chunk in chain.stream({"text": prompt_text}):
        print(chunk, end="", flush=True)
    print()


# Pipeline 5: Chaining dengan transformasi
transform_chain = (
    RunnablePassthrough.assign(
        word_count=RunnableLambda(lambda x: len(x["text"].split())),
        char_count=RunnableLambda(lambda x: len(x["text"])),
    )
    | RunnableLambda(lambda x: {
        **x,
        "summary_prompt": f"Rangkum teks berikut ({x['word_count']} kata) dalam 1 kalimat:\n{x['text']}",
    })
    | RunnablePassthrough.assign(
        summary=(
            RunnableLambda(lambda x: x["summary_prompt"])
            | ChatPromptTemplate.from_template("{text}")
            | llm
            | StrOutputParser()
        )
    )
)


if __name__ == "__main__":
    print("=== Multi-step Content Pipeline ===")
    result = content_pipeline.invoke({"topic": "Kecerdasan Buatan di Indonesia"})
    print(f"Draft (100 char): {result['draft'][:100]}...")
    print(f"\nOutline:\n{result['outline']}")
    print(f"\nKeywords: {result['keywords']}")

    print("\n=== Moderation Chain ===")
    texts = ["Ini adalah konten yang baik dan edukatif.", "Hei semua!"]
    for text in texts:
        result = moderation_chain.invoke({"text": text})
        print(f"  '{text}' -> {result}")

    print("\n=== Transform Chain ===")
    sample_text = "Python adalah bahasa pemrograman yang sangat populer untuk data science dan kecerdasan buatan karena sintaksnya yang bersih."
    result = transform_chain.invoke({"text": sample_text})
    print(f"Words: {result['word_count']}, Chars: {result['char_count']}")
    print(f"Summary: {result['summary']}")
