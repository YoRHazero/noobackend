from sqlmodel import SQLModel
from app.models.catalog import SourceCatalogBase


class CatalogItemResponse(SourceCatalogBase):
    best_model_name: str | None = None
    plot_url_dict: dict[str, str] | None = None
    posterior_url_dict: dict[str, str] | None = None
    model_comparison_plot_url: str | None = None
    best_model_plot_url: str | None = None
    best_model_posterior_url: str | None = None


class PaginatedCatalogResponse(SQLModel):
    items: list[CatalogItemResponse]
    total: int
    page: int
    page_size: int
