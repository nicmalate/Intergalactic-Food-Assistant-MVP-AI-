import os
from dotenv import load_dotenv

from langchain_groq.chat_models import ChatGroq

# langchain -> langchain_classic
from langchain_classic.chains import create_retrieval_chain
from langchain_classic.chains.combine_documents import create_stuff_documents_chain
from langchain_core.prompts import ChatPromptTemplate

from .retriever import get_retriever

from .reranker import rerank_documents


def build_chain():
    
    load_dotenv()
    GROQ_KEY = os.getenv("GROQ_API_KEY")

    llm = ChatGroq(
        model_name="llama-3.3-70b-versatile",  
        groq_api_key=GROQ_KEY,
        temperature=0
    )

    retriever = get_retriever()

    prompt = ChatPromptTemplate.from_messages(
        [
            ("system", "Usa SOLO le informazioni nel context per rispondere:\n{context}"),
            ("human", "{input}")
        ]
    )

    
    combine_docs_chain = create_stuff_documents_chain(llm, prompt)

    def rag_pipeline(inputs):

        query = inputs["input"]

        # retrieval -> rerank
        docs = retriever.invoke(query)
        docs = rerank_documents(query, docs, top_k=3)

        result = combine_docs_chain.invoke({
            "input": query,
            "context": docs
        })

        return {"answer": result}

    return rag_pipeline
