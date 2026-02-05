from sqlmodel import SQLModel, Field, Relationship, JSON
from datetime import datetime, timezone


# ------------------------------- Parent Table ------------------------------- #
class SourceCatalogBase(SQLModel):
    id: str = Field(
        primary_key=True,
        index=True,
        description="The unique identifier for the source (e.g. RA_DEC).",
    )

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
    fit_results: list["FitResult"] = Relationship(
        back_populates="source",
        sa_relationship_kwargs={"cascade": "all, delete"},
    )

    # Backward compatibility helper if needed, but better to migrate
    @property
    def spectral_fit_results(self):
        return self.fit_results


# -------------------------------- New Schema -------------------------------- #


class FitResult(SQLModel, table=True):
    """
    Represents a single submission of a fitting job.
    One source can have multiple fit results (different trials).
    """

    id: int | None = Field(default=None, primary_key=True)
    source_id: str = Field(foreign_key="sourcecatalog.id", index=True)
    job_id: str = Field(
        index=True, unique=True, description="UUID from the execution engine"
    )

    created_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))
    best_model_name: str | None = Field(
        default=None, description="Name of the model determined to be best"
    )

    global_priors: dict | None = Field(
        default=None, sa_type=JSON, description="Global constraints if any"
    )

    # Relationships
    source: SourceCatalog = Relationship(back_populates="fit_results")
    model_results: list["ModelResult"] = Relationship(
        back_populates="fit_result", sa_relationship_kwargs={"cascade": "all, delete"}
    )

    @property
    def best_model(self) -> "ModelResult | None":
        return next((m for m in self.model_results if m.is_best), None)


class ModelResult(SQLModel, table=True):
    """
    Represents one specific model configuration (e.g. 'Double Gaussian') within a run.
    Stores the quality metrics.
    """

    id: int | None = Field(default=None, primary_key=True)
    fit_result_id: int = Field(foreign_key="fitresult.id", index=True)

    model_label: str = Field(
        index=True, description="System label, e.g. 'broad_line_fit'"
    )

    # Metrics
    waic: float | None = Field(default=None, index=True)
    waic_se: float | None = Field(default=None)

    is_best: bool = Field(default=False)

    trace_file: str | None = Field(
        default=None, description="Filename of the trace file (relative to assets)"
    )

    # Relationships
    fit_result: FitResult = Relationship(back_populates="model_results")
    components: list["ModelComponent"] = Relationship(
        back_populates="model_result", sa_relationship_kwargs={"cascade": "all, delete"}
    )


class ModelComponent(SQLModel, table=True):
    """
    Represents a mathematical component (Linear, Gaussian) of a global model.
    Stores physical parameters extracted for queryability.
    """

    id: int | None = Field(default=None, primary_key=True)
    model_result_id: int = Field(foreign_key="modelresult.id", index=True)

    component_label: str = Field(..., description="System label, e.g. 'g1'")
    component_type: str = Field(..., description="Type, e.g. 'gaussian', 'linear'")

    physical_name: str | None = Field(
        default=None, index=True, description="User interpretation, e.g. 'OIII'"
    )

    # Promoted Columns for Searchability
    amplitude: float | None = Field(default=None, index=True)
    amplitude_error: float | None = Field(
        default=None, description="Standard error of amplitude"
    )

    fwhm_kms: float | None = Field(default=None, index=True, description="FWHM in km/s")
    fwhm_kms_error: float | None = Field(
        default=None, description="Standard error of FWHM in km/s"
    )

    # Full config (Priors, Initial Values)
    parameters_json: dict = Field(default_factory=dict, sa_type=JSON)

    # Relationships
    model_result: ModelResult = Relationship(back_populates="components")
