# 🥗 NutriCare AI — RAG-Based Nutrition Chatbot

NutriCare AI is an intelligent nutrition assistant built using a Retrieval-Augmented Generation (RAG) pipeline. It provides personalized diet recommendations, nutritional guidance, and interactive conversations using LLM-based reasoning combined with a structured MySQL-backed user memory system.

This project integrates **Mistral 7B** for generation, **HuggingFace embeddings**, and **ChromaDB** for fast semantic search, enabling accurate, context-aware responses tailored to user interactions.

---

## 🚀 Features

### 🔹 Retrieval-Augmented Generation (RAG)
NutriCare AI retrieves the most relevant nutritional knowledge from a custom dataset using:
- **Embedding model:** `sentence-transformers/all-MiniLM-L6-v2`
- **Vector store:** `ChromaDB`

### 🔹 LLM-Based Text Generation
- Uses the **Mistral 7B** language model for high-quality natural language responses.
- Prompt templates dynamically incorporate retrieved context + personalized user data.

### 🔹 User Memory & Personalization
- All user interactions are stored in a **MySQL** database.
- User histories are periodically *summarized* using embedding-based similarity and stored as compressed context for efficient retrieval.
- Summarized memory is injected into prompts at runtime to deliver personalized responses.

### 🔹 Context-Aware Nutrition Guidance
NutriCare AI uses:
- Dietary history  
- User preferences  
- Previous chats  
- Retrieved domain knowledge  
…to tailor accurate dietary recommendations and explanations.

---

## 🧱 System Architecture

### 1. **User Query**
The user sends a nutrition-related question or request.

### 2. **Embedding + Vector Search**
- Query is embedded using `all-MiniLM-L6-v2`
- Semantic search in **ChromaDB** retrieves relevant nutrition documents

### 3. **User Memory Retrieval**
- Chat history and MySQL-stored user data are fetched
- Long histories are summarized to maintain context without exceeding token limits

### 4. **Prompt Construction**
A dynamic prompt template combines:
- Retrieved documents  
- User memory summary  
- Live query  

### 5. **LLM Generation**
The **Mistral 7B** model generates a final response.

### 6. **Interaction Logging**
- Query, response, user stats, and summary updates are persisted in MySQL.

---

## 🛠️ Tech Stack

### **Core Components**
| Component | Technology |
|----------|------------|
| LLM | Mistral 7B |
| Embedding Model | `all-MiniLM-L6-v2` |
| Vector Database | ChromaDB |
| Relational DB | MySQL |
| Backend | Python |
| Inference | HuggingFace / GGUF runtime |

---

## 📂 Project Structure (Suggested)

