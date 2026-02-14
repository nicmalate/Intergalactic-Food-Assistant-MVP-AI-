import pandas as pd
from rag.qa_chain import build_chain

qa = build_chain()

df = pd.read_csv("data/questions.csv", header=None)
df = df.iloc[:, 0:1] 
df.columns = ["question"]

answers = []

for q in df["question"]:
    result = qa({"input": q})
    answers.append(result["answer"])

df["model_answer"] = answers
df.to_csv("results.csv", index=False)
print("Risultati pronti!")
