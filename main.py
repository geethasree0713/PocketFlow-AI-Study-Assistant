"""
main.py

Entry point of the PocketFlow RAG project.

This script:
1. Loads sample documents
2. Runs offline flow (chunking + embedding + indexing)
3. Accepts a user query
4. Runs online flow (retrieve + generate answer)
"""

import sys
from flow import offline_flow, online_flow


def run_rag_demo():
    """
    Runs a complete RAG (Retrieval-Augmented Generation) pipeline.

    Steps:
    1. Index documents (offline flow)
    2. Take user query
    3. Retrieve most relevant document
    4. Generate answer using LLM
    """

    # --------------------------------------------------
    # 📄 Sample documents (you can replace with your own)
    # --------------------------------------------------
    texts = [

        # PocketFlow info
        """Pocket Flow is a 100-line minimalist LLM framework
        Lightweight: Just 100 lines. Zero bloat, zero dependencies.
        Expressive: Supports Agents, Workflow, RAG.
        Install using: pip install pocketflow""",

        # Fictional medical device
        """NeurAlign M7 is a non-invasive neural alignment device.
        Improves neuroplasticity and PTSD treatment outcomes.
        Developed in 2024 by Cortex Medical.""",

        # Fictional history
        """The Velvet Revolution of Caldonia ended a 40-year rule.
        Led by Eliza Markovian through peaceful protests.
        Resulted in democratic elections in 1968.""",

        # Fictional tech
        """Q-Mesh is a high-speed data synchronization protocol.
        Supports 500,000 transactions per second.
        Uses very low energy compared to blockchain.""",

        # Scientific research
        """Mycelium Strain HI-271 removes 99.7% of toxic chemicals.
        Works with soil bacteria and cleans pollution in 60 days."""
    ]

    print("=" * 50)
    print("📚 PocketFlow RAG Document Retrieval")
    print("=" * 50)

    # --------------------------------------------------
    # 🔍 Default query
    # --------------------------------------------------
    default_query = "How to install PocketFlow?"

    # If user provides query via command line → use it
    query = default_query
    for arg in sys.argv[1:]:
        if arg.startswith("--"):
            query = arg[2:]   # remove "--"
            break

    print(f"\n💬 Query: {query}")

    # --------------------------------------------------
    # 🧠 Shared memory (used across all nodes)
    # --------------------------------------------------
    shared = {
        "texts": texts,                  # original documents
        "embeddings": None,              # document vectors
        "index": None,                  # FAISS index
        "query": query,                 # user query
        "query_embedding": None,        # query vector
        "retrieved_document": None,     # best match
        "generated_answer": None        # final output
    }

    # --------------------------------------------------
    # ⚙️ OFFLINE FLOW (runs once)
    # --------------------------------------------------
    print("\n⚙️ Running offline flow (indexing documents)...")
    offline_flow.run(shared)

    # --------------------------------------------------
    # ⚡ ONLINE FLOW (runs per query)
    # --------------------------------------------------
    print("\n⚡ Running online flow (answering query)...")
    online_flow.run(shared)


# --------------------------------------------------
# 🚀 Entry point
# --------------------------------------------------
if __name__ == "__main__":
    run_rag_demo()