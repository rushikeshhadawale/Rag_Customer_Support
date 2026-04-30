from langchain_openai import ChatOpenAI

llm = ChatOpenAI(model="gpt-3.5-turbo", temperature=0)

def generate_answer(query, docs):
    context = "\n\n".join([doc.page_content for doc in docs])

    prompt = f"""
You are a customer support assistant.

Use ONLY the provided context.

Context:
{context}

Question:
{query}

Answer:
"""

    return llm.invoke(prompt).content