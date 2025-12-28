import os

import pytest
import requests
from langchain_mistralai import ChatMistralAI
from langchain_ollama import OllamaLLM
from langchain_openai import ChatOpenAI
from openai import models
from ragas import SingleTurnSample
from ragas.llms import LangchainLLMWrapper
from ragas.metrics import LLMContextPrecisionWithoutReference, context_precision, LLMContextPrecisionWithReference


@pytest.mark.asyncio
async def test_context_precision():
    # create a object of class for that specific metric
    os.environ["MISTRAL_API_KEY"] = "apikey"
    llm = ChatMistralAI(
        model="mistral-large-latest",
        temperature = 0
    )
    langchain_llm = LangchainLLMWrapper(llm)
    context_precision = LLMContextPrecisionWithReference(llm = langchain_llm)
    # Feed data
    question = "How many articles and downloadable resource are there in the API testing course"
    response_dict = requests.post(
        "https://rahulshettyacademy.com/rag-llm/ask",
        json={"question": question, "chat_history": []},
    ).json()

    response_list = []
    for i in range(len(response_dict["retrieved_docs"])):
        test = response_dict["retrieved_docs"][i]["page_content"]
        response_list.append(test)


    response_list_new = [response_list[1],response_list[0], response_list[2], response_list[1]]

    sample = SingleTurnSample(
        user_input = question,
        reference = response_dict["answer"],
        retrieved_contexts = response_list_new
    )
    score = await context_precision.single_turn_ascore(sample=sample)
    print("score is ", score)
    assert score > 0.8