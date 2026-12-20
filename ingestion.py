import asyncio
from typing import Any
from dotenv import load_dotenv
from langchain_core.documents import Document
from langchain_tavily import TavilyCrawl, TavilyExtract, TavilyMap
from langchain_text_splitters import RecursiveCharacterTextSplitter
from logger import Colors, log_error, log_header, log_info, log_success, log_warning
from backend.model import configure_ssl_context, get_embeddings, vector_store

load_dotenv()


ssl_context = configure_ssl_context()
embeddings = get_embeddings()

tv_extract = TavilyExtract()
tv_map = TavilyMap(max_depth=5, max_breadth=20, max_pages=1000)
tv_crawl = TavilyCrawl(extract=tv_extract)


def _get_documents(results: list[dict[str, Any]]) -> list[Document]:
    """Converte os resultados do Tavily em uma lista de Documentos."""
    documents: list[Document] = []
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


async def batch_index_documents(documents: list[Document], batch_size: int = 10):
    """Indexa documentos em lotes"""
    log_header("FASE DE INDEXAÇÃO")
    log_info(
        f"Total de documentos a serem indexados: {len(documents)}", Colors.DARKCYAN
    )
    # Criando lotes de documentos
    batches = [
        documents[i : i + batch_size] for i in range(0, len(documents), batch_size)
    ]
    log_info(f"Total de lotes a serem processados: {len(batches)}", Colors.DARKCYAN)

    # Processa os documentos de forma concorrente
    async def process_batch(batch: list[Document], batch_number: int):
        log_info(
            f"Iniciando indexação do lote {batch_number + 1}/{len(batches)}",
            Colors.YELLOW,
        )
        try:
            await vector_store.aadd_documents(batch)
            log_success(f"Lote {batch_number + 1} indexado com sucesso!")
        except Exception as e:
            log_error(f"Erro ao indexar o lote {batch_number + 1}: {e}")
            return False
        return True

    # Process batches concurrently
    tasks = [process_batch(batch, i + 1) for i, batch in enumerate(batches)]
    results = await asyncio.gather(*tasks, return_exceptions=True)

    # Count for successful batches
    successful_batches = sum(1 for result in results if result is True)
    if successful_batches == len(batches):
        log_success(
            "Vector Store Indexing: Todos os lotes foram indexados com sucesso!"
        )
    else:
        log_warning(
            f"Vector Store Indexing: {len(batches) - successful_batches} lotes falharam durante a indexação."
        )


async def main():
    log_header("Iniciando o processo de ingestão de dados...")
    try:
        # Exemplo de URL para ingestão
        url = "https://python.langchain.com/"
        log_info(f"Iniciando a ingestão de dados da URL: {url}", Colors.YELLOW)

        # Crawl e extração de dados
        documents: list[Document] = await tv_crawl.ainvoke(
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
            chunk_size=4000, chunk_overlap=200
        )
        splitted_documents = text_splitter.split_documents(all_docs)
        log_success(f"Divididos em {len(splitted_documents)} chunks.")

        # Processa os documentos de forma concorrente
        await batch_index_documents(splitted_documents, batch_size=10)

        log_header("PROCESSO DE INGESTÃO CONCLUÍDO")
        log_success("Documentos armazenados com sucesso no vetor store.")
        log_info("Summary: ", Colors.BOLD)
        log_info(f"Total de documentos extraídos: {len(all_docs)}", Colors.DARKCYAN)
        log_info(
            f"Total de chunks armazenados no vetor store: {len(splitted_documents)}",
            Colors.DARKCYAN,
        )
    except Exception as e:
        log_error(f"Erro durante o processo de ingestão: {e}")


if __name__ == "__main__":
    asyncio.run(main())
