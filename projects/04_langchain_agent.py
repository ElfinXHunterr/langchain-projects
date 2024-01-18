"""
04 - LangChain Agent dengan Tools
Agent yang menggunakan tools melalui LangChain framework.
"""

import os
import math
from dotenv import load_dotenv
from langchain_openai import ChatOpenAI
from langchain.agents import AgentExecutor, create_openai_tools_agent
from langchain.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain.tools import tool

load_dotenv()
llm = ChatOpenAI(model=os.getenv("OPENAI_MODEL", "gpt-4"), temperature=0)


# Definisi tools menggunakan @tool decorator
@tool
def kalkulator(ekspresi: str) -> str:
    """Hitung ekspresi matematika. Contoh: '2 + 2', '10 * 5', 'sqrt(144)'"""
    try:
        safe_expr = ekspresi.replace("sqrt", "math.sqrt").replace("^", "**")
        allowed_names = {"math": math, "__builtins__": {}}
        result = eval(safe_expr, allowed_names)  # noqa: S307
        return f"{ekspresi} = {result}"
    except Exception as e:
        return f"Error: {str(e)}"


@tool
def konversi_mata_uang(amount: float, from_currency: str, to_currency: str) -> str:
    """Konversi mata uang. Mendukung: IDR, USD, EUR, SGD, JPY"""
    rates = {
        "USD": 1.0, "IDR": 15800.0, "EUR": 0.92,
        "SGD": 1.34, "JPY": 149.5,
    }
    fc = from_currency.upper()
    tc = to_currency.upper()
    if fc not in rates or tc not in rates:
        return f"Mata uang {fc} atau {tc} tidak didukung"
    result = amount / rates[fc] * rates[tc]
    return f"{amount} {fc} = {result:,.2f} {tc}"


@tool
def cek_hari(tanggal: str) -> str:
    """Cek hari dari tanggal (format: YYYY-MM-DD)"""
    from datetime import datetime
    try:
        dt = datetime.strptime(tanggal, "%Y-%m-%d")
        hari = ["Senin", "Selasa", "Rabu", "Kamis", "Jumat", "Sabtu", "Minggu"]
        return f"{tanggal} adalah hari {hari[dt.weekday()]}"
    except ValueError:
        return "Format tanggal salah. Gunakan YYYY-MM-DD"


@tool
def cari_info_kota(kota: str) -> str:
    """Cari informasi tentang kota di Indonesia"""
    data = {
        "jakarta": "Jakarta: ibukota Indonesia, populasi ~10.6 juta, di Pulau Jawa, zona waktu WIB (UTC+7)",
        "surabaya": "Surabaya: kota terbesar kedua, populasi ~2.9 juta, ibukota Jawa Timur",
        "bandung": "Bandung: kota mode dan kuliner, populasi ~2.5 juta, ibukota Jawa Barat, ketinggian 768m",
        "bali": "Bali: pulau wisata terkenal, populasi ~4.3 juta, dikenal dengan budaya Hindu dan pantainya",
        "medan": "Medan: kota terbesar di Sumatera, populasi ~2.5 juta, ibukota Sumatera Utara",
    }
    return data.get(kota.lower(), f"Informasi tentang {kota} tidak tersedia.")


def buat_agent(tools_list: list) -> AgentExecutor:
    prompt = ChatPromptTemplate.from_messages([
        ("system", "Kamu adalah asisten yang helpful. Gunakan tools yang tersedia untuk menjawab pertanyaan."),
        ("human", "{input}"),
        MessagesPlaceholder(variable_name="agent_scratchpad"),
    ])
    agent = create_openai_tools_agent(llm, tools_list, prompt)
    return AgentExecutor(agent=agent, tools=tools_list, verbose=True, max_iterations=5)


if __name__ == "__main__":
    tools = [kalkulator, konversi_mata_uang, cek_hari, cari_info_kota]
    agent = buat_agent(tools)

    pertanyaan = [
        "Berapa hasil sqrt(625) dan konversikan 1000 USD ke IDR?",
        "Tanggal 17 Agustus 1945 hari apa? Dan ceritakan tentang Jakarta.",
    ]

    for p in pertanyaan:
        print(f"\n{'='*50}\nPertanyaan: {p}")
        result = agent.invoke({"input": p})
        print(f"\nJawaban: {result['output']}")
