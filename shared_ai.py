import ssl
import os
import certifi

from langchain_openai import OpenAIEmbeddings


def configure_ssl_context() -> ssl.SSLContext:
    """Configura o contexto SSL para usar o certificado CA do certifi."""
    ssl_context = ssl.create_default_context(cafile=certifi.where())
    os.environ["SSL_CERT_FILE"] = certifi.where()
    os.environ["REQUESTS_CA_BUNDLE"] = certifi.where()
    return ssl_context


def get_embeddings() -> OpenAIEmbeddings:
    """Retorna uma instância de OpenAIEmbeddings."""
    return OpenAIEmbeddings(
        model="text-embedding-3-small",
        chunk_size=50,
        retry_min_seconds=10,
        show_progress_bar=False,
    )
