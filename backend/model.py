import os
import ssl
from dotenv import load_dotenv
import certifi
from langchain_chroma import Chroma
from langchain_ollama import OllamaEmbeddings

load_dotenv()

OLLAMA_URL = "http://192.168.1.3:11434"


def configure_ssl_context() -> ssl.SSLContext:
    """Configura o contexto SSL para usar o certificado CA do certifi."""
    ssl_context = ssl.create_default_context(cafile=certifi.where())
    os.environ["SSL_CERT_FILE"] = certifi.where()
    os.environ["REQUESTS_CA_BUNDLE"] = certifi.where()
    return ssl_context


def get_embeddings() -> OllamaEmbeddings:
    """Retorna uma instância de OllamaEmbeddings."""
    return OllamaEmbeddings(model="nomic-embed-text", base_url=OLLAMA_URL)


vector_store: Chroma = Chroma(
    collection_name=os.getenv("INDEX_NAME", "langchain-docs"),
    embedding_function=get_embeddings(),
    persist_directory=os.getenv("CHROMA_DB_PATH", "db"),
)
