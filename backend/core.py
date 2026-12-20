import os
import chromadb
from dotenv import load_dotenv
from langchain.agents import create_agent
from langchain.chat_models import init_chat_model
from langchain.messages import ToolMessage
from langchain.tools import tool
from langchain_ollama import OllamaEmbeddings, ChatOllama
from model import get_embeddings, vector_store

load_dotenv()

OLLAMA_URL = "http://192.168.1.3:11434"


def create_vector_store() -> chromadb.Collection:
    """Cria e retorna uma instância de ChromaDB."""
    collection = os.getenv("INDEX_NAME", "langchain-docs")
    client = chromadb.PersistentClient(path=os.getenv("CHROMA_DB_PATH", "db"))
    if client.list_collections() and collection in [
        col.name for col in client.list_collections()
    ]:
        return client.get_collection(name=collection)
    return client.create_collection(name=collection)


# Inicializar embeddings
embeddings = get_embeddings()

# Inicializar o armazenamento de vetores
create_vector_store()

# Inicializar o modelo do chat
MODEL = init_chat_model(
    model="gemma3:1b", model_provider="ollama", temperature=0.2, max_tokens=2000
)

llm = ChatOllama(
    model="qwen3.5:2b",
    model_provider="ollama",
    temperature=0.2,
    max_tokens=2000,
    base_url=OLLAMA_URL,
)


@tool(response_format="content_and_artifact")
def retrieve_context(query: str):
    """Recupera documentaçãoi relevante para ajudar a responder perguntas do usuário sobre o Langchain"""
    retriever = vector_store.as_retriever()
    # Recuperando os 4 documentos mais similares
    docs = retriever.invoke(query, k=4)

    # Serializando os documentos para utilização no modelo
    serialized = "\n".join(
        (
            f"Source: {doc.metadata.get('source', 'Unknown')}\nContent: {doc.page_content}"
        )
        for doc in docs
    )

    # Retorna tanto o resultado serializado quanto os documentos similares
    return serialized, docs


def run_llm(query: str) -> dict[str, any]:
    """
    Executa o pipeline RAG para responder uma pergunta utilizando os documentos recuperados.

    Args:
        query: A pergunta do usuário

    Returns:
        Dicionário contendo:
            - answer: A resposta gerada
            - context: Lista de documentos recuperados
    """
    # Criando o agente que irá utilizar a ferramenta (tool)
    system_prompt = (
        "Você é um agente de IA que juda a responder perguntas obre a documentação do Langchain. "
        "Você tem acesso a uma ferramenta que recupera a documentação relevante. "
        "Use a ferramenta para encontrar informações relevantes antes de responder as perguntas. "
        "Sempre cite as fontes que você utiliza nas suas respostas. "
        "Se você não encontrar a resposta nas documentações, informe isso ao usuário."
    )
    agent = create_agent(llm, tools=[retrieve_context], system_prompt=system_prompt)

    # Construindo a lista de mensagens
    messages = [{"role": "user", "content": query}]

    # Invocando o agente
    response = agent.invoke({"messages": messages})

    # Extraindo a repsosta a partir da última mensagem da IA
    answer = response["messages"][-1].content

    # Extraindo os documentos de contexto a partir dos artefatos da ToolMessage (mensagem da ferramenta)
    context_docs = []
    for message in response["messages"]:
        # Checando se a mensagem é uma ToolMessage e se ela possui um artefato
        if isinstance(message, ToolMessage) and hasattr(message, "artifact"):
            context_docs.extend(message.artifact)

    return {"answer": answer, "context": context_docs}


if __name__ == "__main__":
    result = run_llm(query="O que são deep agents?")
    print(f"Resultado: {result}")
