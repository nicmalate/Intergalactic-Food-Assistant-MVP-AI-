from langchain_chroma  import Chroma
from langchain_huggingface import HuggingFaceEmbeddings


def get_retriever():

    embeddings = HuggingFaceEmbeddings(
        model_name="sentence-transformers/all-MiniLM-L6-v2"
    )

    vectordb = Chroma(
        persist_directory="vector_db",
        embedding_function=embeddings
    )

    return vectordb.as_retriever(search_kwargs={"k": 10}) # 4 before reranker
