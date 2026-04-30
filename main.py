from modules.document_loader import load_pdf
from modules.chunking import split_documents
from modules.vector_store import create_or_load_vectorstore
from modules.retriever import get_retriever
from modules.query_processor import generate_answer
from modules.graph_workflow import build_graph
from modules.hitl import escalate_to_human

def setup_pipeline():
    print("Loading PDF...")
    docs = load_pdf("data/knowledge.pdf")

    print("Chunking...")
    chunks = split_documents(docs)

    print("Creating Vector DB...")
    db = create_or_load_vectorstore(chunks)

    retriever = get_retriever(db)

    return retriever

def main():
    retriever = setup_pipeline()

    graph = build_graph(generate_answer, escalate_to_human)

    print("\nRAG Customer Support Assistant Ready!\n")

    while True:
        query = input("Ask your question (or 'exit'): ")

        if query.lower() == "exit":
            break

        state = {
            "query": query,
            "retriever": retriever
        }

        result = graph.invoke(state)

        print("\nAnswer:")
        print(result["answer"])
        print("\n" + "="*50 + "\n")

if __name__ == "__main__":
    main()