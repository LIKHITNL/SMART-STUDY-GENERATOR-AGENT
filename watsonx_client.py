"""
╔══════════════════════════════════════════════════════════════════════════════╗
║          IBM Smart Study Generator Agent — watsonx_client.py               ║
║          Handles IBM Watsonx.ai authentication, LLM calls, embeddings       ║
╚══════════════════════════════════════════════════════════════════════════════╝
"""

import os
from dotenv import load_dotenv
from ibm_watsonx_ai import APIClient, Credentials
from ibm_watsonx_ai.foundation_models import ModelInference
from ibm_watsonx_ai.foundation_models.utils.enums import DecodingMethods
from ibm_watsonx_ai.metanames import GenTextParamsMetaNames as GenParams
from ibm_watsonx_ai.foundation_models.embeddings import Embeddings

load_dotenv()

# ──────────────────────────────────────────────────────────────────────────────
#  Singleton client initialisation
# ──────────────────────────────────────────────────────────────────────────────
_client: APIClient | None = None


def get_client() -> APIClient:
    """Return (or lazily initialise) the IBM Watsonx APIClient."""
    global _client
    if _client is None:
        credentials = Credentials(
            url=os.getenv("IBM_WATSONX_URL", "https://us-south.ml.cloud.ibm.com"),
            api_key=os.getenv("IBM_WATSONX_API_KEY", ""),
        )
        _client = APIClient(credentials)
    return _client


def get_llm_model() -> ModelInference:
    """Return a configured Watsonx ModelInference instance for generation."""
    client = get_client()
    project_id = os.getenv("IBM_WATSONX_PROJECT_ID", "")
    model_id = os.getenv("IBM_LLM_MODEL_ID", "ibm/granite-3-3-8b-instruct")

    params = {
        GenParams.DECODING_METHOD: DecodingMethods.GREEDY,
        GenParams.MAX_NEW_TOKENS: int(os.getenv("AGENT_MAX_TOKENS", 2048)),
        GenParams.TEMPERATURE: float(os.getenv("AGENT_TEMPERATURE", 0.3)),
        GenParams.TOP_P: float(os.getenv("AGENT_TOP_P", 0.9)),
        GenParams.STOP_SEQUENCES: ["<|endoftext|>"],
    }

    return ModelInference(
        model_id=model_id,
        api_client=client,
        project_id=project_id,
        params=params,
    )


def get_embeddings_model() -> Embeddings:
    """Return a Watsonx Embeddings instance."""
    client = get_client()
    project_id = os.getenv("IBM_WATSONX_PROJECT_ID", "")
    embed_model_id = os.getenv(
        "IBM_EMBED_MODEL_ID", "ibm/slate-125m-english-rtrvr"
    )
    return Embeddings(
        model_id=embed_model_id,
        api_client=client,
        project_id=project_id,
    )


def generate_text(prompt: str) -> str:
    """
    Direct text generation via Watsonx LLM.
    Returns the generated string or an error message.
    """
    try:
        model = get_llm_model()
        response = model.generate_text(prompt=prompt)
        return response
    except Exception as exc:
        return f"[Watsonx Error] {exc}"


def embed_texts(texts: list[str]) -> list[list[float]]:
    """Embed a list of strings and return their vectors."""
    try:
        embed_model = get_embeddings_model()
        response = embed_model.embed_documents(texts=texts)
        return response
    except Exception as exc:
        print(f"[Embedding Error] {exc}")
        return [[] for _ in texts]
