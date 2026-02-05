from datetime import datetime
from pydantic import BaseModel
from sqlmodel import SQLModel
from app.models.catalog import SourceCatalogBase


class FitResultSummary(BaseModel):
    job_id: str
    created_at: datetime
    best_model_name: str | None = None
    trace_url_dict: dict[str, str] = {}


class CatalogItemResponse(SourceCatalogBase):
    fit_history: list[FitResultSummary] = []


class PaginatedCatalogResponse(SQLModel):
    items: list[CatalogItemResponse]
    total: int
    page: int
    page_size: int
