import os
import sys
from langchain_docling import DoclingLoader
from docling.chunking import HybridChunker
from langchain_huggingface.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_core.documents import Document

# --- Configuration ---
FILE_PATH = ["/Users/meghna/tvara4/data/Apple.pdf"] 
EMBED_MODEL_ID = "intfloat/e5-small-v2"
QUESTION = "What is apple?"

def validate_inputs(file_paths, query):
    if not query or not query.strip():
        print("Error: Query cannot be empty.")
        sys.exit(1)
    for path in file_paths:
        if not os.path.exists(path):
            print(f"Error: File not found at {path}")
            sys.exit(1)

def mock_gpt5_nano(context_chunks, query):
    joined_context = "\n".join([c.page_content[:200] for c in context_chunks])
    return (
        f"GPT-5-Nano Answer:\n"
        f"Based on the retrieved context, I found {len(context_chunks)} relevant sections. "
        f"The answer to '{query}' is supported by this text: ... {joined_context[:50]} ..."
    )

def run_rag_pipeline():
    validate_inputs(FILE_PATH, QUESTION)
    print(f"--- Processing: {FILE_PATH} ---")

    print("Loading PDF with Docling...")
    loader = DoclingLoader(
        file_path=FILE_PATH,
        chunker=HybridChunker(tokenizer=EMBED_MODEL_ID, token_size=512) 
    )
    docs = loader.load()
    
    if not docs:
        print("Error: No documents parsed.")
        return

    print(f"Generated {len(docs)} chunks.")

    print("Building FAISS Index (Flat)...")
    embedding = HuggingFaceEmbeddings(model_name=EMBED_MODEL_ID)
    
    vectorstore = FAISS.from_documents(docs, embedding)

    print(f"Querying: '{QUESTION}'")
    results_with_scores = vectorstore.similarity_search_with_score(QUESTION, k=3)

    retrieval_output = {
        "chunks": [doc.page_content for doc, score in results_with_scores],
        "scores": [float(score) for doc, score in results_with_scores]
    }

    print("\n--- Retrieval Output (Requirement C) ---")
    print(retrieval_output)

    final_answer = mock_gpt5_nano([doc for doc, score in results_with_scores], QUESTION)
    print("\n--- Final Answer ---")
    print(final_answer)

if __name__ == "__main__":
    run_rag_pipeline()