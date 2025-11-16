from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_community.chat_models import ChatOllama
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import Chroma
from langchain.chains import create_retrieval_chain
from langchain.chains.combine_documents import create_stuff_documents_chain
from typing import List
from src.core.config import (
    RAG_MODEL_NAME, SUMMARY_MODEL_NAME, EMBEDDING_MODEL_ID, CHROMA_PATH
)

# Initialize Components
# ----------------------------------------------------------------------
# 1. Embeddings Model for Vector Store
embeddings = HuggingFaceEmbeddings(model_name=EMBEDDING_MODEL_ID)

# 2. Vector Store/Retriever
vectorstore = Chroma(persist_directory=CHROMA_PATH, embedding_function=embeddings)
retriever = vectorstore.as_retriever()

# 3. LLM Models for different tasks
rag_llm = ChatOllama(model=RAG_MODEL_NAME)
summary_llm = ChatOllama(model=SUMMARY_MODEL_NAME)


# --- Summarization Chain (Method B) ---
# Used to convert raw progress data into a narrative summary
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
# Used to answer the user's question with full context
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

question_answering_prompt = ChatPromptTemplate.from_messages(
    [
        ("system", RAG_SYSTEM_PROMPT),
        ("human", "{input}"),
    ]
)

# Create the core RAG chain components
document_chain = create_stuff_documents_chain(rag_llm, question_answering_prompt)
rag_chain = create_retrieval_chain(retriever, document_chain)

# --- Service Class ---
class LLMService:
    def __init__(self):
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
        response = self.rag_chain.invoke({
            "input": user_question,
            "user_profile": user_profile,
            "progress_summary": progress_summary,
            "history": history,
            "history_length": history_length
        })
        return response.get("answer", "I couldn't generate a response.")