#!/usr/bin/env python3

import os
import pickle
import numpy as np
import faiss
from sentence_transformers import SentenceTransformer

# Configuration
EMBEDDING_MODEL = "all-MiniLM-L6-v2"
FAISS_INDEX_PATH = "../faiss_index"

def load_search_infrastructure():
    model = SentenceTransformer(EMBEDDING_MODEL)
    
    index_file = os.path.join(FAISS_INDEX_PATH, "cosmic_flux.index")
    print("Loading FAISS index...")
    index = faiss.read_index(index_file)
    
    metadata_file = os.path.join(FAISS_INDEX_PATH, "chunks_metadata.pkl")
    print("  📋 Loading metadata...")
    with open(metadata_file, 'rb') as f:
        metadata = pickle.load(f)
    
    print(f"oaded index with {index.ntotal} vectors")
    return model, index, metadata

def search_knowledge_base(query, model, index, metadata, k=3):
    print(f"\n🔍 Searching: '{query}'")
    
    query_embedding = model.encode([query], convert_to_numpy=True)
    
    distances, indices = index.search(query_embedding, k)
    
    results = []
    print(f"📊 Found {len(indices[0])} results:\n")
    
    for i, (distance, idx) in enumerate(zip(distances[0], indices[0])):
        if idx == -1:  # No result found
            continue
            
        chunk_data = metadata[idx]
        result = {
            "rank": i + 1,
            "distance": distance,
            "source": chunk_data["metadata"]["source_title"],
            "text": chunk_data["text"],
            "id": chunk_data["id"]
        }
        results.append(result)
        
        text_preview = result["text"][:300] + "..." if len(result["text"]) > 300 else result["text"]
        print(f"🔸 Result {result['rank']}")
        print(f"   Source: {result['source']}")
        print(f"   Distance: {result['distance']:.4f}")
        print(f"   Text: {text_preview}")
        print()
    
    return results

def main():
    model, index, metadata = load_search_infrastructure()
    
    test_queries = [
        "Who is Krix Vexthalar and what did he accomplish?",
        "What is Cosmic Flux and how does it work?",
        "Tell me about the Void Sphere weapon",
        "Who were Krix's mentors and teachers?",
        "What happened on the desert planet Pyraxis?"
    ]
    
    print("\nRunning predefined test queries:")
    print("-" * 50)
    
    for query in test_queries:
        search_knowledge_base(query, model, index, metadata, k=2)
        print("-" * 50)
    
    # Interactive mode
    print("\nInteractive mode (press Enter with empty query to exit):")
    while True:
        query = input("\nEnter your query: ").strip()
        if not query:
            break
        
        search_knowledge_base(query, model, index, metadata, k=3)
    
if __name__ == "__main__":
    main()


