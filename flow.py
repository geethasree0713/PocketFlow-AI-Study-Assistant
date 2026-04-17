"""
flow.py

This file defines how different nodes are connected
to form the complete RAG pipeline.

There are two flows:
1. Offline Flow  → prepares data (chunk + embed + index)
2. Online Flow   → handles query (retrieve + answer)
"""

from pocketflow import Flow
from nodes import (
    EmbedDocumentsNode,
    CreateIndexNode,
    EmbedQueryNode,
    RetrieveDocumentNode,
    ChunkDocumentsNode,
    GenerateAnswerNode
)


# =========================================================
# 🔹 OFFLINE FLOW (runs once)
# =========================================================
def get_offline_flow():
    """
    This flow prepares the documents.

    Steps:
    1. Chunk documents
    2. Convert chunks to embeddings
    3. Store embeddings in FAISS index
    """

    # Create nodes
    chunk_docs_node = ChunkDocumentsNode()
    embed_docs_node = EmbedDocumentsNode()
    create_index_node = CreateIndexNode()
    
    # Connect nodes (pipeline)
    # Output of one node → input of next node
    chunk_docs_node >> embed_docs_node >> create_index_node
    
    # Define flow starting point
    offline_flow = Flow(start=chunk_docs_node)
    
    return offline_flow


# =========================================================
# 🔹 ONLINE FLOW (runs per query)
# =========================================================
def get_online_flow():
    """
    This flow processes user queries.

    Steps:
    1. Convert query to embedding
    2. Retrieve most relevant document
    3. Generate answer using LLM
    """

    # Create nodes
    embed_query_node = EmbedQueryNode()
    retrieve_doc_node = RetrieveDocumentNode()
    generate_answer_node = GenerateAnswerNode()
    
    # Connect nodes
    embed_query_node >> retrieve_doc_node >> generate_answer_node
    
    # Define flow starting point
    online_flow = Flow(start=embed_query_node)
    
    return online_flow


# =========================================================
# 🔹 Initialize flows (used in main.py)
# =========================================================
offline_flow = get_offline_flow()
online_flow = get_online_flow()