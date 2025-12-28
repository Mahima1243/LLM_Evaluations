import os

import pytest
from langchain_mistralai import ChatMistralAI
from ragas.llms import LangchainLLMWrapper

os.environ["MISTRAL_API_KEY"] = "key"

@pytest.fixture
def llm_wrapper():
    llm = ChatMistralAI(
        model="mistral-large-latest",
        temperature=0
    )
    langchain_llm = LangchainLLMWrapper(llm)
    return langchain_llm