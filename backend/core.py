import os
from dotenv import load_dotenv
from langchain_openai import OpenAIEmbeddings
from langchain.agents import create_agent
from langchain.chat_models import init_chat_model
from langchain.messages import ToolMessage
from langchain.tools import tool
from langchain_pinecone import PineconeVectorStore

load_dotenv()


def get_embeddings() -> OpenAIEmbeddings:
    """Retorna uma instância de OpenAIEmbeddings."""
    return OpenAIEmbeddings(
        model="text-embedding-3-small",
        chunk_size=50,
        retry_min_seconds=10,
        show_progress_bar=False,
    )


# Inicializar embeddings
embeddings = get_embeddings()

# Inicializar o armazenamento de vetores
vector_store = PineconeVectorStore(index_name="langchain-docs", embedding=embeddings)

# Inicializar o modelo do chat
MODEL = init_chat_model(model="gpt-5.2", model_provider="openai")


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
    agent = create_agent(MODEL, tools=[retrieve_context], system_prompt=system_prompt)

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


if __name__ == "main":
    result = run_llm(query="O que são deep agents?")
    print(result)
