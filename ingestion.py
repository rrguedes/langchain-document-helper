import asyncio
import os
import ssl
from typing import List, Any, Dict
import certifi
from dotenv import load_dotenv
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_openai import OpenAIEmbeddings
from langchain_pinecone import PineconeVectorStore
from langchain_tavily import TavilyCrawl, TavilyExtract, TavilyMap

from logger import log_info, log_success, log_error, log_warning, log_header, Colors

from shared_ai import configure_ssl_context, get_embeddings

load_dotenv()


ssl_context = configure_ssl_context()
embeddings = get_embeddings()
vector_store = PineconeVectorStore(
    index_name=os.getenv("INDEX_NAME"),
    embedding=embeddings,
)
tv_extract = TavilyExtract()
tv_map = TavilyMap(max_depth=5, max_breadth=20, max_pages=1000)
tv_crawl = TavilyCrawl(extract=tv_extract)


def _get_documents(results: List[Dict[str, Any]]) -> List[Document]:
    """Converte os resultados do Tavily em uma lista de Documentos."""
    documents: List[Document] = []
    for result in results:
        if "raw_content" not in result or not result["raw_content"]:
            log_warning(
                f"Documento sem conteúdo encontrado: {result.get('url', 'URL desconhecida')}"
            )
        else:
            content = result.get("raw_content", "")
            metadata = {
                "source": result.get("url", ""),
            }
            documents.append(Document(page_content=content, metadata=metadata))
    return documents


async def main():
    log_header("Iniciando o processo de ingestão de dados...")
    try:
        # Exemplo de URL para ingestão
        url = "https://python.langchain.com/"
        log_info(f"Iniciando a ingestão de dados da URL: {url}", Colors.YELLOW)

        # Crawl e extração de dados
        documents: List[Document] = await tv_crawl.ainvoke(
            url,
            {
                "max_depth": 5,
                "extract_depth": "advanced",
                "instructions": "Extraia o conteúdo textual relevante, incluindo títulos, subtítulos e parágrafos, ignorando anúncios e elementos de navegação.",
            },
        )

        if not documents:
            log_warning("Nenhum documento foi extraído.", Colors.YELLOW)
            return
        all_docs = _get_documents(documents["results"])
        log_success(f"Extraídos {len(all_docs)} documentos.")

        # Divisão de texto em chunks
        text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=1000, chunk_overlap=200
        )
        split_documents: List[Document] = []

        for doc in all_docs:
            chunks = text_splitter.split_text(doc)
            for chunk in chunks:
                split_documents.append(
                    Document(page_content=chunk, metadata=doc.metadata)
                )

        log_success(f"Divididos em {len(split_documents)} chunks.")

        # Armazenamento no vetor store
        vector_store.add_documents(split_documents)
        log_success("Documentos armazenados com sucesso no vetor store.")
    except Exception as e:
        log_error(f"Ocorreu um erro durante o processo de ingestão: {e}")


if __name__ == "__main__":
    asyncio.run(main())
