import pytest
from Crypto.SelfTest.Hash.test_HMAC import test_data
from markdown_it.rules_block import reference
from pyarrow.dataset import dataset
from ragas import SingleTurnSample, EvaluationDataset, evaluate, MultiTurnSample
from ragas.messages import HumanMessage, AIMessage
from ragas.metrics import ResponseRelevancy, FactualCorrectness, LLMContextRecall, TopicAdherenceScore
from langchain_community.embeddings import HuggingFaceEmbeddings
from sympy import content

from utils import load_test_data, get_llm_response


#@pytest.mark.parametrize("getData", load_test_data("Test_data_FaithFulness.json"), indirect=True)
@pytest.mark.asyncio
async def test_topicAdherence(llm_wrapper, getData):
    topic_score = TopicAdherenceScore(llm=llm_wrapper)
    score = await topic_score.multi_turn_ascore(getData)
    print(score)





@pytest.fixture
def getData(request):
    # test_data = request.param
    # response = get_llm_response(test_data)
    conversation = [
        HumanMessage(content = "What can we learn from 'Postman - Learn API Testing from Scratch with Live Projects' course?"),
        AIMessage(content = "This course teaches you how to perform API testing with Postman, covering both manual and automated testing techniques. \n\nYou'll learn:\n\n*  Postman tool features and functionalities\n*  Automating REST APIs using JSON parsers\n*  Automating SOAP Web Services using XML parsing\n*  Generating client reports for API test results\n*  Using Postman's NewMan tool for automated testing from the command line (CLI)\n*  Integrating Postman with Jenkins for CI/CD pipelines\n*  API authorization techniques, including OAuth\n\n\nThe course provides hands-on examples and covers topics like Postman setup, collections, environments, and variable scopes.  \n"),
        HumanMessage(content = "can you given me details about Rest api"),
        AIMessage(content = "REST (REpresentational State Transfer) APIs are architectural styles for designing networked applications. They rely on a stateless client-server model, where clients (like web browsers or mobile apps) make requests to servers to access or modify resources. \n\nHere's a breakdown of key REST API concepts:\n\n* **Resources:**  Data or functionality exposed by the API. They are identified by unique URLs (e.g., `/users/123` for a specific user).\n* **Endpoints:** Specific URLs that represent actions you can perform on resources. For example, `/users` might be the endpoint for listing all users, while `/users/123/update` would be for updating a specific user.\n* **HTTP Methods:**  Actions performed on resources using specific HTTP verbs:\n    * **GET:** Retrieve data from a resource.\n    * **POST:** Create a new resource.\n    * **PUT:** Update an existing resource.\n    * **DELETE:** Remove a resource.\n* **Payload:** Data sent with a request (e.g., in the body of a POST or PUT request) to create or modify resources. It's often in JSON or XML format.\n* **Parameters:**  Values added to URLs to refine requests (e.g., `?page=2` to retrieve the second page of results).\n* **Status Codes:**  Numerical codes returned by the server to indicate the success or failure of a request (e.g., 200 OK for success, 404 Not Found for an error).\n\n\n\nLet me know if you'd like more details on any specific aspect of REST APIs!\n")
    ]
    reference = [ """
    The AI should:
    1. Given me related to the API testing
    2. There should be REST(REpresentational State Transfer)  api information 
    """
    ]
    sample = MultiTurnSample(user_input=conversation, reference_topics=reference)

    return sample