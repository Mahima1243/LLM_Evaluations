import os

import pytest
from langchain import requests
from langchain_mistralai import ChatMistralAI
from langsmith.schemas import Dataset
from ragas import SingleTurnSample, evaluate
from ragas.llms import LangchainLLMWrapper
from datasets import Dataset
from ragas.metrics import LLMContextPrecisionWithReference, Faithfulness, AnswerRelevancy, answer_relevancy


@pytest.mark.asyncio
async def test_context_precision():
    # create a object of class for that specific metric
    os.environ["MISTRAL_API_KEY"] = "apikey"
    llm = ChatMistralAI(
        model="mistral-large-latest",
        temperature = 0
    )
    langchain_llm = LangchainLLMWrapper(llm)
    faithfulness = AnswerRelevancy(llm = langchain_llm)
    # Feed data
    # question = "How many articles and downloadable resource are there in the API testing course"
    # response_dict = requests.post(
    #     "https://rahulshettyacademy.com/rag-llm/ask",
    #     json={"question": question, "chat_history": []},
    # ).json()
    #
    # response_list = []
    # for i in range(len(response_dict["retrieved_docs"])):
    #     test = response_dict["retrieved_docs"][i]["page_content"]
    #     response_list.append(test)
    #
    #
    # response_list_new = [response_list[1],response_list[0], response_list[2], response_list[1]]

    data = {
        "question" : ["Who developed the theory of relativity?"],
        "answer" : ["Albert Einstein developed the theory of relativity. Theory of relativity developed in 1988"],
        "contexts" : ["Albert Einstein developed the theory of relativity.", "Mahima developed in 1988"]
    }

    dataset = Dataset.from_dict(data)
    score = answer_relevancy.score(dataset)
    #score = evaluate(sample, metrics=[answer_relevancy])
    #score = await faithfulness.single_turn_ascore(sample=sample)
    print("score is ", score)
    #assert score > 0.8