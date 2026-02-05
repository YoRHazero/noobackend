from typing import Annotated
from collections.abc import Generator
from sqlmodel import Session
from fastapi import Depends
from app.database import get_catalog_engine, get_cache_engine


def get_cache_session() -> Generator[Session, None, None]:
    engine = get_cache_engine()
    with Session(engine) as session:
        yield session


cacheSessionDep = Annotated[Session, Depends(get_cache_session)]


def get_catalog_session() -> Generator[Session, None, None]:
    engine = get_catalog_engine()
    with Session(engine) as session:
        yield session


catalogSessionDep = Annotated[Session, Depends(get_catalog_session)]
