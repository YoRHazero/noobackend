from sqlmodel import SQLModel, Field, Relationship, JSON
from datetime import datetime, timezone


# ------------------------------- Parent Table ------------------------------- #
class SourceCatalogBase(SQLModel):
    id: str = Field(primary_key=True, index=True)

    ra: float
    dec: float
    ref_basename: str = Field(
        ...,
        description="The basename of the grism file whose WCS is used to convert pixel to world coordinates.",
    )
    pixel_x: int = Field(
        ..., description="The x-coordinate of the source in pixel coordinates, integer."
    )
    pixel_y: int = Field(
        ..., description="The y-coordinate of the source in pixel coordinates, integer."
    )
    z: float | None = Field(
        default=None, description="The redshift of the source, if available."
    )
    user: str | None = Field(
        default=None, description="The user who created this source.", index=True
    )
    tags: list[str] = Field(
        default_factory=list,
        sa_type=JSON,
        description="The tags of the source, if available.",
    )
    created_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))


class SourceCatalog(SourceCatalogBase, table=True):
    spectral_fit_results: list["SpectralFitResult"] = Relationship(
        back_populates="source",
        sa_relationship_kwargs={"cascade": "all, delete"},
    )


# -------------------------------- Child Table ------------------------------- #


class SpectralFitResult(SQLModel, table=True):
    id: int | None = Field(default=None, primary_key=True)
    source_id: str = Field(foreign_key="sourcecatalog.id", index=True)
    delta_waic: float | None = Field(
        default=None,
        description="The delta WAIC value for the best model compared to the second best model. If only one model fitted, this will be waic value",
    )
    delta_waic_se: float | None = Field(
        default=None,
        description="The standard error of the delta WAIC value. If only one model fitted, this will be waic_se value",
    )
    best_model_name: str = Field(
        ..., description="The name of the best fitting model configuration."
    )
    trace_filename_dict: dict[str, str] = Field(
        default_factory=dict,
        sa_type=JSON,
        description="The dictionary mapping model names to their fitting trace filenames saved in temp.",
    )
    plot_url_dict: dict[str, str] = Field(
        default_factory=dict,
        sa_type=JSON,
        description="The dictionary mapping model names to their fitting plot URLs saved in assets.",
    )
    posterior_url_dict: dict[str, str] = Field(
        default_factory=dict,
        sa_type=JSON,
        description="The dictionary mapping model names to their posterior plot URLs saved in assets.",
    )
    model_comparison_plot_url: str = Field(
        ..., description="The URL of the model comparison plot saved in assets."
    )
    full_results_json: str = Field(
        ..., description="The full fitting results stored as a JSON string."
    )
    fit_request_json: str = Field(
        ..., description="The full fitting request stored as a JSON string."
    )
    saved_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))

    source: SourceCatalog = Relationship(back_populates="spectral_fit_results")
