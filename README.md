# Diet Recommendation Chatbot 🥑

A personalized diet recommendation system powered by a multi-component RAG (Retrieval-Augmented Generation) pipeline.

## Features
- **User Profile Management**: Stores user data like age, weight, health conditions, and goals.
- **ML Diet Classifier**: A machine learning model that predicts a baseline diet based on user attributes.
- **Rule Engine**: Overrides or refines the ML prediction based on explicit user goals and health constraints.
- **RAG System**: Retrieves relevant dietary guidelines from a knowledge base to augment an LLM's response.
- **Personalized Recommendations**: Generates a customized diet plan and rationale for the user.

## Getting Started

### 1. Prerequisites
- Python 3.8+
- PostgreSQL
- Docker (optional, but recommended for production)

### 2. Setup
1. Clone the repository:
   ```bash
   git clone [https://github.com/your-username/your-repo-name.git](https://github.com/your-username/your-repo-name.git)
   cd diet-chatbot