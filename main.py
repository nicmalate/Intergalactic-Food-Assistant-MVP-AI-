from rag.qa_chain import build_chain

qa = build_chain()

while True:
    q = input("Question: ")

    result = qa({"input": q})

    print(result['answer'])
