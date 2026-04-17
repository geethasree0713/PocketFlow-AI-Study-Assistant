# 📚 PocketFlow AI Study Assistant

An AI-powered **Retrieval-Augmented Generation (RAG)** system built using PocketFlow.
It performs semantic search on documents and generates accurate answers using an LLM.

---

## 🚀 Features

* 📄 Document Chunking for better processing
* 🔍 Semantic Search using embeddings
* ⚡ Fast retrieval with FAISS index
* 🤖 LLM-based answer generation
* 🧠 Context-aware responses

---

## 🛠️ Tech Stack

* Python
* PocketFlow
* FAISS (Vector Search)
* OpenAI API (Embeddings + LLM)

---

## 🔄 How It Works

1. Documents are split into smaller chunks
2. Each chunk is converted into embeddings (vectors)
3. Embeddings are stored in a FAISS index
4. User query is converted into embedding
5. Most relevant document is retrieved
6. LLM generates answer based on retrieved context

---

## 📂 Project Structure

```
pocketflow-rag/
│
├── main.py        # Entry point
├── flow.py        # Flow definitions
├── nodes.py       # Node implementations
├── utils.py       # LLM + embedding functions
├── requirements.txt
└── README.md
```

---

## ⚙️ Installation

```bash
pip install -r requirements.txt
```

---

## 🔑 Setup API Key

This project uses OpenAI APIs.

### Windows

```bash
setx OPENAI_API_KEY "your-api-key-here"
```

### Mac/Linux

```bash
export OPENAI_API_KEY="your-api-key-here"
```

---

## ▶️ Run the Project

```bash
python main.py
```

Optional: Pass your own query

```bash
python main.py --What is PocketFlow?
```

---

## 💡 Example

**Query:**

```
How to install PocketFlow?
```

**Output:**

```
pip install pocketflow
```

---

## 🎯 Use Cases

* AI Study Assistant
* Document Search System
* Knowledge Retrieval Chatbot
* Internal Company QA Bot

---

## ⚠️ Notes

* Do NOT hardcode your API key in the code
* Ensure you have OpenAI credits to run embeddings & LLM

---

## 📌 Future Improvements

* Add support for PDFs
* Use top-k retrieval (k > 1)
* Build a web UI
* Add conversation memory

---

