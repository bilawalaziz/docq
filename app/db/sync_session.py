from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker
from app.config import settings

# Use a synchronous driver for background workers
SYNC_DATABASE_URL = settings.db_url.replace("+asyncpg", "")

sync_engine = create_engine(SYNC_DATABASE_URL, echo=settings.debug)
SyncSessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=sync_engine)
