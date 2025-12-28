## LLM Evaluations with Ragas

This repository contains a collection of **pytest-based evaluation scripts** for measuring the quality of LLM / RAG systems using the **[ragas](https://github.com/explodinggradients/ragas)** metrics library.  
The tests exercise different aspects of retrieval-augmented generation, such as:

- **Faithfulness / Factual correctness**
- **Answer / Response relevancy**
- **Context precision and context recall**
- **Topic adherence in multi‑turn conversations**

The evaluations primarily call a demo RAG endpoint exposed at `rahulshettyacademy.com/rag-llm/ask` and use an LLM served via **Mistral** (through `langchain_mistralai`) wrapped in a `LangchainLLMWrapper`.

---

## Repository Structure

- **`conftest.py`** – Defines the shared `llm_wrapper` pytest fixture using `ChatMistralAI`.
- **`utils.py`** – Helper functions for:
  - Loading JSON test data from the `testdata/` directory.
  - Calling the external RAG API endpoint and returning its JSON response.
- **`answer_relevence.py`** – Async pytest for **faithfulness / answer relevance** using `ragas.metrics.Faithfulness` and `SingleTurnSample`.
- **`context_precision.py`** – Async pytest for **context precision with reference** using `LLMContextPrecisionWithReference`.
- **`context_recall.py`** – Async pytest for **context recall** using `LLMContextRecall`.
- **`FaithFulness_Factual_response.py`** – Async pytest combining **response relevancy** (and scaffolding for factual correctness) using `EvaluationDataset`, `evaluate`, and sentence embeddings.
- **`FaithFulness.py`** – Example of computing **answer relevancy** scores over a small in‑memory dataset using `ragas.metrics.answer_relevancy`.
- **`Mult-turn_converstion.py`** – Async pytest for **topic adherence** over a multi‑turn conversation using `MultiTurnSample` and `TopicAdherenceScore`.

> Note: Several modules also include extra imports and commented code that illustrate alternative evaluation setups; these are not all exercised by default.

---

## Requirements

You will need **Python 3.9+** (recommended) and at least the following Python packages:

- `pytest`
- `ragas`
- `langchain-mistralai`
- `langchain-openai` (optional, only if you want to use OpenAI models)
- `langchain-ollama` (optional, for local models via Ollama)
- `langchain-community`
- `datasets`
- `langsmith`
- `requests`

Install them into a virtual environment, for example:

```bash
python -m venv .venv
source .venv/bin/activate  # On Windows: .venv\Scripts\activate
pip install pytest ragas langchain-mistralai langchain-openai langchain-ollama langchain-community datasets langsmith requests
```

If you prefer, you can add these dependencies to a `requirements.txt` and install with:

```bash
pip install -r requirements.txt
```

---

## Environment Configuration

The tests expect an LLM backed by **Mistral**:

- Set the Mistral API key in the environment before running tests:

```bash
export MISTRAL_API_KEY="your_mistral_api_key"
```

The actual tests currently set placeholder values (e.g. `"apikey"` / `"key"`) for demonstration purposes, so you may want to:

- Override the environment variable on the command line, **or**
- Edit `conftest.py` / individual test files to read the key from the environment instead of hard‑coding it.

Some tests also rely on the public demo RAG endpoint:

- `https://rahulshettyacademy.com/rag-llm/ask`

Make sure you have network access and that this endpoint is reachable when running the evaluations.

---

## Test Data

The helper `utils.load_test_data()` loads JSON from the `testdata/` directory, for example:

- `Test_data_Framework_Answer_relevence.json`
- `Test_data_FaithFulness.json`

A typical JSON entry is expected to contain at least:

- **`"question"`** – The user query to send to the RAG endpoint.

The RAG endpoint itself is expected to return a JSON payload that includes:

- **`"answer"`** – The model’s answer.
- **`"retrieved_docs"`** – A list of documents, each with a `"page_content"` field.

These are converted into `SingleTurnSample` / `MultiTurnSample` objects for ragas.

---

## Running the Tests

From the project root:

```bash
pytest -s
```

To run an individual evaluation file, for example context precision:

```bash
pytest -s context_precision.py
```

Because several tests are **async**, the project uses `pytest.mark.asyncio` and an async event loop to execute them.

---

## Notes on the Existing Code

- There are some **unused imports and placeholder environment variables** in the test modules; they are harmless for running the current tests but could be cleaned up.
- Some file and function names (for example `answer_relevence.py` and `test_faithfulness`) are slightly inconsistent; renaming them for clarity is optional but recommended if you plan to extend this suite.
- The evaluation scripts are primarily intended as **examples / a starting point** for building your own LLM evaluation workflows with ragas; you can copy and adapt them to your own models and data sources.


