from sqlalchemy import Column, Integer, String, Float, DateTime, ForeignKey, Text, JSON
from sqlalchemy.orm import relationship
from datetime import datetime
from src.core.database import Base

class User(Base):
    __tablename__ = "users"
    id = Column(Integer, primary_key=True, index=True)
    email = Column(String, unique=True, index=True, nullable=False)
    name = Column(String, nullable=False)
    age = Column(Integer)
    weight_kg = Column(Float)
    health_conditions = Column(JSON, default={}) # JSON for flexibility
    goal = Column(Text) # The user's main fitness/health goal

    progress = relationship("UserProgress", back_populates="user")
    history = relationship("ConversationHistory", back_populates="user")

class UserProgress(Base):
    __tablename__ = "user_progress"
    id = Column(Integer, primary_key=True, index=True)
    user_id = Column(Integer, ForeignKey("users.id"), nullable=False)
    logged_at = Column(DateTime, default=datetime.utcnow)
    metric_type = Column(String, nullable=False) # e.g., 'Weight', 'Steps', 'Sleep'
    metric_value_float = Column(Float) # Stores the value of the metric

    user = relationship("User", back_populates="progress")

class ConversationHistory(Base):
    __tablename__ = "conversation_history"
    id = Column(Integer, primary_key=True, index=True)
    user_id = Column(Integer, ForeignKey("users.id"), nullable=False)
    timestamp = Column(DateTime, default=datetime.utcnow)
    role = Column(String) # 'user' or 'assistant'
    content = Column(Text)

    user = relationship("User", back_populates="history")