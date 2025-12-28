import os

import pytest
import requests
from langchain_mistralai import ChatMistralAI
from ragas import SingleTurnSample
from ragas.llms import LangchainLLMWrapper
from ragas.metrics import LLMContextRecall


@pytest.mark.asyncio
async def test_context_recall():

    os.environ["MISTRAL_API_KEY"] = "apikey"
    llm = ChatMistralAI(
        model="mistral-large-latest",
        temperature=0
    )
    llm_dict = {"llm": llm}  # Assuming the expected type is a dictionary with a key 'llm'
    langchain_llm = LangchainLLMWrapper(llm)
    context_recall = LLMContextRecall(llm=langchain_llm)



    question = "How many articles are there in the API testing course"
    response_dict = requests.post(
        "https://rahulshettyacademy.com/rag-llm/ask",
        json={"question": question, "chat_history": []},
    ).json()

    response_list = []
    for i in range(len(response_dict["retrieved_docs"])):
        test = response_dict["retrieved_docs"][i]["page_content"]
        response_list.append(test)


    response_list_new = [ "abc", "xyz", "p1", "23"]
    print(response_list_new)

    sample = SingleTurnSample(
        user_input=question,
        reference=response_dict["answer"],
        retrieved_contexts=response_list
    )
    score = await context_recall.single_turn_ascore(sample=sample)
    print(score)