#!/usr/bin/env python3

import os
import time
import json
import pickle
from pathlib import Path
from typing import List, Dict, Any

import numpy as np
import faiss
from sentence_transformers import SentenceTransformer
from langchain.text_splitter import RecursiveCharacterTextSplitter

# Configuration
EMBEDDING_MODEL = "all-MiniLM-L6-v2"
KNOWLEDGE_BASE_DIR = "../knowledge_base"
FAISS_INDEX_PATH = "../faiss_index"
CHUNK_SIZE = 300  # words
CHUNK_OVERLAP = 50  # words

class KnowledgeBaseIndexerFAISS:

    def __init__(self):
        print(f"Initializing Knowledge Base Indexer (FAISS)")
        print(f"Model: {EMBEDDING_MODEL}")
        print(f"Source: {KNOWLEDGE_BASE_DIR}")
        print(f"Index: {FAISS_INDEX_PATH}")

        start_time = time.time()
        self.embedding_model = SentenceTransformer(EMBEDDING_MODEL)
        model_load_time = time.time() - start_time

        test_embedding = self.embedding_model.encode(["test sentence"])
        self.embedding_dim = len(test_embedding[0])

        self.text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=CHUNK_SIZE * 6,  # Approximate words to characters conversion
            chunk_overlap=CHUNK_OVERLAP * 6,
            separators=["\n\n", "\n", ". ", " ", ""]
        )
        
        self.chunks_metadata = []
        
        self.stats = {
            "documents_processed": 0,
            "chunks_created": 0,
            "embeddings_generated": 0,
            "start_time": time.time(),
            "model_load_time": model_load_time
        }
    
    def load_documents(self) -> List[Dict[str, Any]]:
        documents = []
        kb_path = Path(KNOWLEDGE_BASE_DIR)

        for file_path in kb_path.glob("*.txt"):

            with open(file_path, 'r', encoding='utf-8') as f:
                content = f.read().strip()
            
            # Extract title from filename
            title = file_path.stem.replace('_', ' ')
            
            documents.append({
                "filename": file_path.name,
                "title": title,
                "content": content,
                "filepath": str(file_path),
                "word_count": len(content.split())
            })
            
            self.stats["documents_processed"] += 1
        
        total_words = sum(doc["word_count"] for doc in documents)

        return documents
    
    def create_chunks(self, documents: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        chunks = []
        
        print(f"\nCreating chunks (target: {CHUNK_SIZE} words, overlap: {CHUNK_OVERLAP})...")
        
        for doc_idx, doc in enumerate(documents):
            print(f"Processing: {doc['title']}")
            
            # Split text into chunks
            text_chunks = self.text_splitter.split_text(doc["content"])
            
            for chunk_idx, chunk_text in enumerate(text_chunks):
                chunk_id = f"{doc['filename']}_chunk_{chunk_idx}"
                word_count = len(chunk_text.split())
                
                chunk = {
                    "id": chunk_id,
                    "text": chunk_text,
                    "metadata": {
                        "source_file": doc["filename"],
                        "source_title": doc["title"],
                        "source_filepath": doc["filepath"],
                        "chunk_index": chunk_idx,
                        "word_count": word_count,
                        "doc_index": doc_idx
                    }
                }
                
                chunks.append(chunk)
                self.stats["chunks_created"] += 1
            
            print(f"Created {len(text_chunks)} chunks")
        
        avg_words_per_chunk = sum(len(chunk["text"].split()) for chunk in chunks) / len(chunks)
        print(f"Created {len(chunks)} chunks (avg: {avg_words_per_chunk:.1f} words per chunk)")
        
        return chunks
    
    def generate_embeddings(self, chunks: List[Dict[str, Any]]) -> np.ndarray:
        
        texts = [chunk["text"] for chunk in chunks]
        
        start_time = time.time()
        embeddings = self.embedding_model.encode(
            texts, 
            show_progress_bar=True,
            batch_size=32,
            convert_to_numpy=True
        )
        embedding_time = time.time() - start_time
        
        self.stats["embeddings_generated"] = len(embeddings)
        self.stats["embedding_time"] = embedding_time
        
        return embeddings
    
    def build_faiss_index(self, embeddings: np.ndarray, chunks: List[Dict[str, Any]]):
        
        index = faiss.IndexFlatL2(self.embedding_dim)
        
        index.add(embeddings)
        
        self.chunks_metadata = [
            {
                "id": chunk["id"],
                "text": chunk["text"],
                "metadata": chunk["metadata"]
            } for chunk in chunks
        ]

        os.makedirs(FAISS_INDEX_PATH, exist_ok=True)
        
        index_file = os.path.join(FAISS_INDEX_PATH, "cosmic_flux.index")
        faiss.write_index(index, index_file)
        print(f"FAISS index saved to: {index_file}")
        
        metadata_file = os.path.join(FAISS_INDEX_PATH, "chunks_metadata.pkl")
        with open(metadata_file, 'wb') as f:
            pickle.dump(self.chunks_metadata, f)
        print(f"Metadata saved to: {metadata_file}")
        
        embeddings_file = os.path.join(FAISS_INDEX_PATH, "embeddings.npy")
        np.save(embeddings_file, embeddings)
        print(f"Embeddings saved to: {embeddings_file}")
        
        return index
    
    def test_search_quality(self, index: faiss.Index, test_queries: List[str], k: int = 3):
        for i, query in enumerate(test_queries, 1):
            print(f"\n🔸 Test Query {i}: '{query}'")
            
            query_embedding = self.embedding_model.encode([query], convert_to_numpy=True)
            
            distances, indices = index.search(query_embedding, k)
            
            print(f"Found {len(indices[0])} results:")
            
            for j, (distance, idx) in enumerate(zip(distances[0], indices[0])):
                if idx == -1:  # No result found
                    continue
                    
                chunk_data = self.chunks_metadata[idx]
                metadata = chunk_data["metadata"]
                text = chunk_data["text"]
                
                text_preview = text[:200] + "..." if len(text) > 200 else text
                
                print(f"  {j+1}. Source: {metadata['source_title']}")
                print(f"     Distance: {distance:.4f}")
                print(f"     ID: {chunk_data['id']}")
                print(f"     Preview: {text_preview}")
                print()
    
    def save_statistics(self):
        total_time = time.time() - self.stats["start_time"]
        self.stats["total_time"] = total_time
        
        final_stats = {
            **self.stats,
            "model_info": {
                "name": EMBEDDING_MODEL,
                "embedding_dimension": self.embedding_dim,
            },
            "configuration": {
                "chunk_size_words": CHUNK_SIZE,
                "chunk_overlap_words": CHUNK_OVERLAP,
                "knowledge_base_dir": KNOWLEDGE_BASE_DIR,
                "faiss_index_path": FAISS_INDEX_PATH
            },
            "files_created": {
                "faiss_index": os.path.join(FAISS_INDEX_PATH, "cosmic_flux.index"),
                "metadata": os.path.join(FAISS_INDEX_PATH, "chunks_metadata.pkl"),
                "embeddings": os.path.join(FAISS_INDEX_PATH, "embeddings.npy")
            }
        }
        
        stats_file = "../indexing_statistics.json"
        with open(stats_file, 'w', encoding='utf-8') as f:
            json.dump(final_stats, f, indent=2, ensure_ascii=False)
        
        print(f"Statistics saved to: {stats_file}")
        return final_stats

def main():
    test_queries = [
        "Who is the main character and what powers does he have?",
        "What is the ultimate weapon that can destroy planets?", 
        "Tell me about the desert planet where the hero grew up",
        "What is the mystical energy that connects all living things?",
        "Who trained the young hero in combat and wisdom?"
    ]
    
    indexer = KnowledgeBaseIndexerFAISS()
    
    try:
        documents = indexer.load_documents()
        
        chunks = indexer.create_chunks(documents)
        
        embeddings = indexer.generate_embeddings(chunks)
        
        index = indexer.build_faiss_index(embeddings, chunks)
        
        indexer.test_search_quality(index, test_queries)
        
        stats = indexer.save_statistics()
        
        # Final summary
        print("\n" + "=" * 80)
        print("INDEXING COMPLETED SUCCESSFULLY!")
        print("=" * 80)
        print(f"Documents processed: {stats['documents_processed']}")
        print(f"✂Chunks created: {stats['chunks_created']}")
        print(f"Embeddings generated: {stats['embeddings_generated']}")
        print(f"Total time: {stats['total_time']:.2f} seconds")
        print(f"Embedding dimension: {stats['model_info']['embedding_dimension']}")
        print(f"Index location: {FAISS_INDEX_PATH}")
        print(f"Statistics file: indexing_statistics.json")
        
    except Exception as e:
        print(f"\n❌ Error during indexing: {e}")
        import traceback
        traceback.print_exc()
        raise

if __name__ == "__main__":
    main()

