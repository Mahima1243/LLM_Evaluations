import pytest
from Crypto.SelfTest.Hash.test_HMAC import test_data
from markdown_it.rules_block import reference
from pyarrow.dataset import dataset
from ragas import SingleTurnSample, EvaluationDataset, evaluate
from ragas.metrics import ResponseRelevancy, FactualCorrectness, LLMContextRecall
from langchain_community.embeddings import HuggingFaceEmbeddings

from utils import load_test_data, get_llm_response


@pytest.mark.parametrize("getData", load_test_data("Test_data_FaithFulness.json"), indirect=True)
@pytest.mark.asyncio
async def test_relevancy_factual(llm_wrapper, getData):
    metrics = [ResponseRelevancy(llm = llm_wrapper)]

    evals_dataset = EvaluationDataset([getData])
    embeddings = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")
    results = evaluate(dataset = evals_dataset, metrics=metrics, embeddings=embeddings)
    print(results)



@pytest.fixture
def getData(request):
    test_data = request.param
    response = get_llm_response(test_data)
    sample = SingleTurnSample(
        user_input=test_data["question"],
        response= response["answer"],
        retrieved_contexts= [doc["page_content"] for doc in response.get("retrieved_docs")],
        reference = ""
    )

    return sample