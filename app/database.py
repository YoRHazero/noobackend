from functools import lru_cache
from sqlmodel import create_engine, SQLModel
from sqlalchemy import event
from app.config import get_env_settings
from app.models.fitjob import FitJob
from app.models.catalog import SourceCatalog, FitResult, ModelResult, ModelComponent

def _enable_wal_on_sqlite(dbapi_con, con_record):
    dbapi_con.execute('PRAGMA journal_mode=WAL;')
    dbapi_con.execute("PRAGMA synchronous=NORMAL;")

@lru_cache()
def get_cache_engine():
    settings = get_env_settings()
    engine = create_engine(settings.cache_db_url, connect_args={"check_same_thread": False})
    event.listen(engine, 'connect', _enable_wal_on_sqlite)
    return engine

@lru_cache()
def get_catalog_engine():
    settings = get_env_settings()
    engine = create_engine(settings.catalog_db_url, connect_args={"check_same_thread": False})
    event.listen(engine, 'connect', _enable_wal_on_sqlite)
    return engine

def create_databases_and_tables():
    cache_engine = get_cache_engine()
    SQLModel.metadata.create_all(
        bind=cache_engine,
        tables=[FitJob.__table__],
    )
    
    catalog_engine = get_catalog_engine()
    SQLModel.metadata.create_all(
        bind=catalog_engine,
        tables=[
            SourceCatalog.__table__,
            FitResult.__table__,
            ModelResult.__table__,
            ModelComponent.__table__,
        ],
    )
