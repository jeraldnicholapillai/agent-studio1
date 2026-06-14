"""
Helper for talking to Azure OpenAI using the connection profile that the
user has marked "active" in the Azure Configuration screen.
"""
from openai import AzureOpenAI
from sqlalchemy.orm import Session

from . import database as db


class AzureNotConfigured(Exception):
    pass


def get_active_config(session: Session) -> db.AzureConfig:
    cfg = session.query(db.AzureConfig).filter(db.AzureConfig.is_active == True).first()  # noqa: E712
    if not cfg:
        raise AzureNotConfigured(
            "No active Azure OpenAI configuration found. "
            "Please add and activate one in the Azure Configuration page."
        )
    return cfg


def get_client(cfg: db.AzureConfig) -> AzureOpenAI:
    return AzureOpenAI(
        azure_endpoint=cfg.endpoint.rstrip("/"),
        api_key=cfg.api_key,
        api_version=cfg.api_version,
    )


def chat_completion(session: Session, messages, temperature=0.7, max_tokens=800,
                     top_p=1.0, tools=None, tool_choice=None):
    cfg = get_active_config(session)
    client = get_client(cfg)
    if not cfg.chat_deployment:
        raise AzureNotConfigured("No chat deployment name configured.")

    kwargs = dict(
        model=cfg.chat_deployment,
        messages=messages,
        temperature=temperature,
        max_tokens=max_tokens,
        top_p=top_p,
    )
    if tools:
        kwargs["tools"] = tools
        if tool_choice:
            kwargs["tool_choice"] = tool_choice

    return client.chat.completions.create(**kwargs)


def embed_texts(session: Session, texts: list[str]) -> list[list[float]]:
    cfg = get_active_config(session)
    client = get_client(cfg)
    if not cfg.embedding_deployment:
        raise AzureNotConfigured("No embedding deployment name configured.")

    # Azure OpenAI embedding endpoints accept batches; chunk defensively.
    all_embeddings = []
    batch_size = 16
    for i in range(0, len(texts), batch_size):
        batch = texts[i:i + batch_size]
        resp = client.embeddings.create(model=cfg.embedding_deployment, input=batch)
        all_embeddings.extend([d.embedding for d in resp.data])
    return all_embeddings


def test_connection(cfg: db.AzureConfig) -> dict:
    """Quick connectivity test used by the UI 'Test Connection' button."""
    result = {"chat": None, "embedding": None}
    client = get_client(cfg)

    if cfg.chat_deployment:
        try:
            client.chat.completions.create(
                model=cfg.chat_deployment,
                messages=[{"role": "user", "content": "ping"}],
                max_tokens=5,
            )
            result["chat"] = "ok"
        except Exception as e:  # noqa: BLE001
            result["chat"] = f"error: {e}"

    if cfg.embedding_deployment:
        try:
            client.embeddings.create(model=cfg.embedding_deployment, input=["ping"])
            result["embedding"] = "ok"
        except Exception as e:  # noqa: BLE001
            result["embedding"] = f"error: {e}"

    return result
