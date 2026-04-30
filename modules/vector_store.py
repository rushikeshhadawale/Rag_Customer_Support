from langchain_community.vectorstores import Chroma
from config import CHROMA_DIR
from modules.embedding import get_embedding_model

def create_or_load_vectorstore(chunks):
    embedding = get_embedding_model()

    db = Chroma.from_documents(
        documents=chunks,
        embedding=embedding,
        persist_directory=CHROMA_DIR
    )

    db.persist()
    return db