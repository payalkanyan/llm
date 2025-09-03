from langchain_chroma import Chroma
from langchain_huggingface import HuggingFaceEmbeddings
from langchain.docstore.document import Document

CHROMA_PATH = "chroma"

# Your Alice in Wonderland text
alice_text = """Alice folded her hands, and began:—
“You are old, Father William,” the young man said, ... (paste full text)"""

def main():
    embedding_function = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")
    db = Chroma(persist_directory=CHROMA_PATH, embedding_function=embedding_function, collection_name="alice")

    # Split into smaller chunks for better search
    chunk_size = 500
    chunks = [alice_text[i:i+chunk_size] for i in range(0, len(alice_text), chunk_size)]
    
    documents = [Document(page_content=c, metadata={"source": "alice_text"}) for c in chunks]

    # Add documents to the DB
    db.add_documents(documents)

    print("Chroma DB created with Alice in Wonderland text.")

if __name__ == "__main__":
    main()
