from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_community.chat_models import ChatOllama
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import Chroma
from langchain_core.runnables import RunnablePassthrough
from typing import List
from src.core.config import (
    RAG_MODEL_NAME, SUMMARY_MODEL_NAME, EMBEDDING_MODEL_NAME, CHROMA_PATH, RETRIEVER_K
)

# Initialize Components
# ----------------------------------------------------------------------
# 1. Embeddings Model for Vector Store
embeddings = HuggingFaceEmbeddings(model_name=EMBEDDING_MODEL_NAME)

# 2. Vector Store/Retriever (Uses updated CHROMA_PATH and k)
vectorstore = Chroma(persist_directory=CHROMA_PATH, embedding_function=embeddings)
retriever = vectorstore.as_retriever(search_kwargs={"k": RETRIEVER_K})

# 3. LLM Models for different tasks
rag_llm = ChatOllama(model=RAG_MODEL_NAME)
summary_llm = ChatOllama(model=SUMMARY_MODEL_NAME)

# --- Utility Function ---
def format_docs(docs):
    """Formats the retrieved documents into a single string."""
    return "\n\n".join(doc.page_content for doc in docs)

# --- Summarization Chain (Method B) (Keep as is) ---
SUMMARY_PROMPT = """
You are an AI data analyst. Your task is to analyze the raw progress data provided below for a user over the last 6 weeks.
Generate a concise, objective narrative summary (maximum 500 tokens) focusing on trends, milestones, and any noteworthy performance changes.
The user is working towards a goal. Use the raw data to assess their performance.
Raw Progress Data:
---
{progress_data}
---
Narrative Summary:
"""
summary_prompt_template = ChatPromptTemplate.from_template(SUMMARY_PROMPT)
summary_chain = (
    summary_prompt_template
    | summary_llm
    | StrOutputParser()
)

# --- RAG Conversational Chain (Main Q&A) ---
# This is the new comprehensive prompt that incorporates all your memory layers.
RAG_SYSTEM_PROMPT = """
You are a highly personalized Conversational Health & Fitness Assistant.
Your response MUST be factual, progress-aware, and provide a next-step recommendation based on ALL the provided context.

Context Sections:
1. USER PROFILE: Defines the user's static data, baseline, and main goal.
{user_profile}

2. PROGRESS SUMMARY: A narrative analysis of the user's last 6 weeks of tracking.
{progress_summary}

3. CONVERSATION HISTORY: The last {history_length} turns of conversation for memory.
{history}

4. KNOWLEDGE BASE: Factual documents retrieved to ensure accuracy.
{context}

Based on all the above, answer the user's question, provide a progress-based assessment, and give a specific, actionable next-step recommendation.
"""

# Define the full chain with all inputs
full_prompt_template = ChatPromptTemplate.from_messages(
    [
        ("system", RAG_SYSTEM_PROMPT),
        ("human", "{question}"), # Use {question} as the input key for the human message
    ]
)

# Define the input keys for the chain
# The retriever output is passed to the 'context' key using format_docs
# All other keys are passed through from the main service call
rag_chain = (
    {
        "context": retriever | format_docs,
        "question": RunnablePassthrough(), # The user's question is passed through as 'question'
        "user_profile": RunnablePassthrough(),
        "progress_summary": RunnablePassthrough(),
        "history": RunnablePassthrough(),
        "history_length": RunnablePassthrough()
    }
    | full_prompt_template
    | rag_llm
    | StrOutputParser()
)


# --- Service Class ---
class LLMService:
    def __init__(self):
        # We only need the chains, not the complex creation functions
        self.rag_chain = rag_chain
        self.summary_chain = summary_chain

    def get_progress_summary(self, progress_data: str) -> str:
        """Generates a narrative summary from raw progress data."""
        return self.summary_chain.invoke({"progress_data": progress_data})

    def answer_question(
        self,
        user_question: str,
        user_profile: str,
        progress_summary: str,
        history: str,
        history_length: int
    ) -> str:
        """Invokes the main RAG chain with all contextual components."""
        
        # All required variables are passed here. The chain handles the mapping.
        response = self.rag_chain.invoke({
            # The 'input' key from main.py is mapped to 'question' here.
            "question": user_question,
            "user_profile": user_profile,
            "progress_summary": progress_summary,
            "history": history,
            "history_length": history_length
        })
        # The chain now returns the final string directly
        return response