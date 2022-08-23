"""
02 - Conversation Chain dengan Memory
LangChain chain yang mengingat riwayat percakapan.
"""

import os
from dotenv import load_dotenv
from langchain_openai import ChatOpenAI
from langchain.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain.schema.output_parser import StrOutputParser
from langchain.schema.runnable import RunnablePassthrough
from langchain.memory import ConversationBufferMemory, ConversationSummaryMemory

load_dotenv()
llm = ChatOpenAI(model=os.getenv("OPENAI_MODEL", "gpt-4"), temperature=0.7)


class ConversationChain:
    """Chain percakapan dengan buffer memory."""

    def __init__(self, system_prompt: str = "Kamu adalah asisten yang helpful."):
        self.memory = ConversationBufferMemory(return_messages=True)
        self.prompt = ChatPromptTemplate.from_messages([
            ("system", system_prompt),
            MessagesPlaceholder(variable_name="history"),
            ("human", "{input}"),
        ])
        self.chain = self.prompt | llm | StrOutputParser()

    def chat(self, pesan: str) -> str:
        history = self.memory.load_memory_variables({})["history"]
        response = self.chain.invoke({"input": pesan, "history": history})
        self.memory.save_context({"input": pesan}, {"output": response})
        return response

    def clear(self):
        self.memory.clear()


class SummaryConversationChain:
    """Chain percakapan dengan summary memory (hemat token)."""

    def __init__(self):
        self.memory = ConversationSummaryMemory(llm=llm, return_messages=True)
        self.prompt = ChatPromptTemplate.from_messages([
            ("system", "Kamu adalah asisten cerdas. Ringkasan percakapan sebelumnya: {history}"),
            ("human", "{input}"),
        ])
        self.chain = self.prompt | llm | StrOutputParser()

    def chat(self, pesan: str) -> str:
        history = self.memory.load_memory_variables({})["history"]
        response = self.chain.invoke({"input": pesan, "history": str(history)})
        self.memory.save_context({"input": pesan}, {"output": response})
        return response


if __name__ == "__main__":
    print("=== Conversation dengan Buffer Memory ===")
    conv = ConversationChain("Kamu adalah tutor Python yang sabar dan friendly.")

    percakapan = [
        "Halo! Aku baru mulai belajar Python.",
        "Apa yang harus aku pelajari pertama?",
        "Bisakah kamu beri contoh variabel di Python?",
        "Oke, sekarang apa perbedaan list dan tuple?",
        "Berdasarkan yang kita bahas tadi, apa rangkuman materi untuk pemula?",
    ]

    for pesan in percakapan:
        print(f"\nUser: {pesan}")
        jawaban = conv.chat(pesan)
        print(f"AI: {jawaban[:200]}{'...' if len(jawaban) > 200 else ''}")
