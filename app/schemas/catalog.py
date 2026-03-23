from datetime import datetime
from pydantic import BaseModel
from sqlmodel import SQLModel
from app.models.catalog import SourceCatalogBase


class FitResultSummary(BaseModel):
    job_id: str
    created_at: datetime
    best_model_name: str | None = None
    trace_url_dict: dict[str, str] = {}


# --- Level 1: List View (Light) ---
class CatalogItemListResponse(SourceCatalogBase):
    fit_count: int = 0
    latest_job_id: str | None = None
    latest_job_status: str | None = None


class PaginatedCatalogListResponse(SQLModel):
    items: list[CatalogItemListResponse]
    total: int
    page: int
    page_size: int


# --- Level 2: Source Detail (Medium) ---
class CatalogSourceDetailResponse(SourceCatalogBase):
    fit_history: list[FitResultSummary] = []


# --- Level 3: Job Detail (Heavy) ---
class ModelComponentResponse(BaseModel):
    component_name: str
    component_type: str
    physical_name: str | None = None
    amplitude: float | None = None
    amplitude_error: float | None = None
    fwhm_kms: float | None = None
    fwhm_kms_error: float | None = None
    parameters_json: dict = {}


class ModelResultResponse(BaseModel):
    model_name: str
    waic: float | None = None
    waic_se: float | None = None
    is_best: bool = False
    trace_file: str | None = None
    components: list[ModelComponentResponse] = []


class FitResultDetailResponse(BaseModel):
    job_id: str
    source_id: str
    created_at: datetime
    best_model_name: str | None = None
    request_json: str | None = None
    spectrum_json: str | None = None
    model_results: list[ModelResultResponse] = []


class CatalogUpdateBody(BaseModel):
    user: str | None = None
    z: float | None = None
    tags: list[str] | None = None
