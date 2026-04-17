"""
nodes.py

This file defines all the Nodes used in the PocketFlow RAG pipeline.

Each Node represents one step in the pipeline:
- Chunking documents
- Creating embeddings
- Building FAISS index
- Query embedding
- Retrieving relevant documents
- Generating final answer
"""

from pocketflow import Node, Flow, BatchNode
import numpy as np
import faiss
from utils import call_llm, get_embedding, fixed_size_chunk


# =========================================================
# 🔹 OFFLINE FLOW NODES (Data Preparation)
# =========================================================

class ChunkDocumentsNode(BatchNode):
    """
    Splits input documents into smaller chunks.
    BatchNode means it processes multiple items (documents).
    """

    def prep(self, shared):
        # Get original texts from shared storage
        return shared["texts"]
    
    def exec(self, text):
        # Split each document into chunks
        return fixed_size_chunk(text)
    
    def post(self, shared, prep_res, exec_res_list):
        # Combine all chunks into one list
        all_chunks = []
        for chunks in exec_res_list:
            all_chunks.extend(chunks)
        
        # Replace original texts with chunked texts
        shared["texts"] = all_chunks
        
        print(f"✅ Created {len(all_chunks)} chunks from {len(prep_res)} documents")
        return "default"


class EmbedDocumentsNode(BatchNode):
    """
    Converts text chunks into embeddings (vectors).
    """

    def prep(self, shared):
        # Get chunked texts
        return shared["texts"]
    
    def exec(self, text):
        # Convert each chunk into embedding
        return get_embedding(text)
    
    def post(self, shared, prep_res, exec_res_list):
        # Convert list of embeddings to numpy array
        embeddings = np.array(exec_res_list, dtype=np.float32)
        
        # Store embeddings
        shared["embeddings"] = embeddings
        
        print(f"✅ Created {len(embeddings)} document embeddings")
        return "default"


class CreateIndexNode(Node):
    """
    Creates a FAISS index for fast similarity search.
    """

    def prep(self, shared):
        return shared["embeddings"]
    
    def exec(self, embeddings):
        print("🔍 Creating search index...")

        # Get embedding vector size
        dimension = embeddings.shape[1]
        
        # Create FAISS index using L2 (Euclidean distance)
        index = faiss.IndexFlatL2(dimension)
        
        # Add embeddings to index
        index.add(embeddings)
        
        return index
    
    def post(self, shared, prep_res, exec_res):
        # Store index
        shared["index"] = exec_res
        
        print(f"✅ Index created with {exec_res.ntotal} vectors")
        return "default"


# =========================================================
# 🔹 ONLINE FLOW NODES (Query Handling)
# =========================================================

class EmbedQueryNode(Node):
    """
    Converts user query into embedding.
    """

    def prep(self, shared):
        return shared["query"]
    
    def exec(self, query):
        print(f"🔍 Embedding query: {query}")
        
        # Convert query into embedding
        query_embedding = get_embedding(query)
        
        # FAISS expects 2D array
        return np.array([query_embedding], dtype=np.float32)
    
    def post(self, shared, prep_res, exec_res):
        shared["query_embedding"] = exec_res
        return "default"


class RetrieveDocumentNode(Node):
    """
    Finds the most relevant document using FAISS similarity search.
    """

    def prep(self, shared):
        return shared["query_embedding"], shared["index"], shared["texts"]
    
    def exec(self, inputs):
        print("🔎 Searching for relevant documents...")

        query_embedding, index, texts = inputs
        
        # Search top 1 most similar document
        distances, indices = index.search(query_embedding, k=1)
        
        best_idx = indices[0][0]
        distance = distances[0][0]
        
        most_relevant_text = texts[best_idx]
        
        return {
            "text": most_relevant_text,
            "index": best_idx,
            "distance": distance
        }
    
    def post(self, shared, prep_res, exec_res):
        shared["retrieved_document"] = exec_res
        
        print(f"📄 Retrieved document (index: {exec_res['index']}, distance: {exec_res['distance']:.4f})")
        print(f"📄 Most relevant text: \"{exec_res['text']}\"")
        
        return "default"


class GenerateAnswerNode(Node):
    """
    Generates final answer using LLM based on retrieved context.
    """

    def prep(self, shared):
        return shared["query"], shared["retrieved_document"]
    
    def exec(self, inputs):
        query, retrieved_doc = inputs
        
        # Prompt given to LLM
        prompt = f"""
Briefly answer the following question based on the context provided:

Question: {query}
Context: {retrieved_doc['text']}

Answer:
"""
        # Call LLM
        answer = call_llm(prompt)
        return answer
    
    def post(self, shared, prep_res, exec_res):
        shared["generated_answer"] = exec_res
        
        print("\n🤖 Generated Answer:")
        print(exec_res)
        
        return "default"