"""
utils.py

This file contains helper functions for:
1. Calling the LLM (language model)
2. Generating embeddings (vector representations)
3. Splitting text into chunks

⚠️ IMPORTANT:
- Do NOT hardcode your API key here
- Set it as an environment variable before running:
    Windows: setx OPENAI_API_KEY "your-api-key-here"
    Mac/Linux: export OPENAI_API_KEY="your-api-key-here"
"""

import numpy as np
from openai import OpenAI

# Create OpenAI client
# It automatically reads API key from environment variable: OPENAI_API_KEY
client = OpenAI()


# -------------------------------
# 🔹 LLM CALL FUNCTION
# -------------------------------
def call_llm(prompt):
    """
    Sends a prompt to the language model and returns the response.

    Input:
        prompt (str): User question or input text

    Output:
        str: Model-generated response
    """
    response = client.chat.completions.create(
        model="gpt-4o",   # You can change model if needed
        messages=[{"role": "user", "content": prompt}]
    )
    
    return response.choices[0].message.content


# -------------------------------
# 🔹 EMBEDDING FUNCTION
# -------------------------------
def get_embedding(text):
    """
    Converts text into a vector (embedding).

    Why?
    - Used for semantic search
    - Helps find similar documents

    Input:
        text (str)

    Output:
        numpy array (vector)
    """
    response = client.embeddings.create(
        model="text-embedding-3-small",  # Efficient + low cost
        input=text
    )

    # Convert to numpy array for FAISS compatibility
    return np.array(response.data[0].embedding, dtype=np.float32)


# -------------------------------
# 🔹 CHUNKING FUNCTION
# -------------------------------
def fixed_size_chunk(text, chunk_size=500, overlap=50):
    """
    Splits large text into smaller chunks.

    Why?
    - LLMs work better with smaller inputs
    - Improves retrieval accuracy

    Input:
        text (str)
        chunk_size (int): size of each chunk
        overlap (int): overlapping characters between chunks

    Output:
        list of text chunks
    """
    chunks = []

    for i in range(0, len(text), chunk_size - overlap):
        chunks.append(text[i:i + chunk_size])

    return chunks


# -------------------------------
# 🔹 TEST BLOCK (for debugging)
# -------------------------------
if __name__ == "__main__":
    print("=== Testing LLM ===")
    print(call_llm("What is AI in one line?"))

    print("\n=== Testing Embeddings ===")
    emb = get_embedding("Hello world")
    print("Embedding shape:", emb.shape)