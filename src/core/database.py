from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker, Session
from sqlalchemy.ext.declarative import declarative_base
from src.core.config import DATABASE_URL

# Create the SQLAlchemy Engine
engine = create_engine(DATABASE_URL)

# Create a configured "Base" class for declarative models
Base = declarative_base()

# Create a SessionLocal class
SessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)

# Dependency to get the database session (used in FastAPI endpoints)
def get_db():
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()

# Utility function to initialize the database (create tables)
def init_db():
    # Base.metadata.drop_all(bind=engine) # Use if needed for fresh start
    Base.metadata.create_all(bind=engine)