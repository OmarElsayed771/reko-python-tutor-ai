# groq_llm.py

import os
from dotenv import load_dotenv
from langchain_groq import ChatGroq

load_dotenv()  # loads GROQ_API_KEY from .env


def load_llm(model_name="meta-llama/llama-4-scout-17b-16e-instruct"):
    """
    Loads a Groq-powered LLM in LangChain format.
    """
    groq_key = os.getenv("GROQ_API_KEY")
    if not groq_key:
        raise ValueError("Missing GROQ_API_KEY in .env file.")

    llm = ChatGroq(
        groq_api_key=groq_key,
        model_name=model_name,
        temperature=0.4, # To be Creative
    )
    return llm
