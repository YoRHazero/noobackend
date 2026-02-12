from typing import Literal
from enum import Enum
from pydantic import BaseModel, Field

from app.schemas.fit_models import WaveRange, FitModel


# ------------------------------------ Fit ----------------------------------- #
class ExtractionConfiguration(BaseModel):
    aperture_size: int = Field(
        default=5, description="The aperture size (in pixels) for spectrum extraction."
    )
    offset: int = Field(
        default=0,
        description="The offset (in pixels along the spatial direction) for spectrum extraction.",
    )
    extract_mode: Literal["GRISMR", "GRISMC"] = Field(
        default="GRISMR", description="The grism mode for spectrum extraction."
    )
    wavelength_range: WaveRange | None = Field(
        default=None,
        description="The wavelength range (in microns) for spectrum extraction. If None, derive from the fit configuration.",
    )


class SourceMetaBodyRequest(BaseModel):
    source_id: str = Field(..., description="A unique identifier for the source.")
    ra: float | None = Field(
        default=None, description="The right ascension (RA) of the source in degrees."
    )
    dec: float | None = Field(
        default=None, description="The declination (Dec) of the source in degrees."
    )
    x: float | None = Field(
        default=None,
        description="The x-coordinate of the source in the detector frame.",
    )
    y: float | None = Field(
        default=None,
        description="The y-coordinate of the source in the detector frame.",
    )
    ref_basename: str | None = Field(
        default=None, description="The reference basename associated with the source."
    )
    group_id: int | None = Field(
        default=None, description="The group ID if applicable."
    )
    z: float | None = Field(
        default=None, description="The redshift of the source, if available."
    )


class ExtractionConfigBodyRequest(BaseModel):
    extraction_config: ExtractionConfiguration = Field(
        ..., description="The extraction configuration for spectrum extraction."
    )
    source_meta: SourceMetaBodyRequest = Field(
        ..., description="The source metadata for fitting."
    )


class FitConfiguration(BaseModel):
    model_name: str
    models: list[FitModel]


class FitBodyRequest(BaseModel):
    extraction: ExtractionConfigBodyRequest
    fit: list[FitConfiguration]


# ----------------------------------- Model ---------------------------------- #
class SingleModelFitResult(BaseModel):
    model_name: str = Field(
        ..., description="The name of the fitting model configuration."
    )
    waic: float = Field(
        ..., description="The WAIC value of the fitting model configuration."
    )
    waic_se: float = Field(..., description="The standard error of the WAIC value.")
    fitted_models: list[FitModel] = Field(
        ..., description="The list of fitted models with their parameters."
    )
    trace_filename: str = Field(
        ...,
        description="The filename where the fitting trace is stored in the temporary directory.",
    )


class FitResultPayload(BaseModel):
    """
    Return payload schema for fitting worker.
    """

    results: dict[str, SingleModelFitResult] = Field(
        ..., description="A dictionary mapping model names to their fitting results."
    )
    best_model_name: str = Field(
        ..., description="The name of the best fitting model configuration."
    )


class JobStatus(str, Enum):
    """
    Enumeration of possible job statuses.
    """

    pending = "pending"
    processing = "processing"
    completed = "completed"
    failed = "failed"
    saved = "saved"


class FitJobStatusResponse(BaseModel):
    job_id: str = Field(..., description="The unique identifier for the fitting job.")
    status: JobStatus = Field(..., description="The current status of the fitting job.")
    error: str | None = Field(
        default=None, description="The error message if the job failed."
    )


# --------------------------------- Summary ---------------------------------- #


class ComponentSummary(BaseModel):
    """
    Lightweight scientific summary of a component (Gaussian/Linear).
    """

    name: str
    physical_name: str | None = None
    component_type: str  # "gaussian", "linear"

    # Common metrics
    amplitude: float | None = None
    amplitude_error: float | None = None

    fwhm_kms: float | None = None
    fwhm_kms_error: float | None = None

    # Line Center / Offset
    center: float | None = None
    center_error: float | None = None


class ModelSummary(BaseModel):
    """
    Summary of a model configuration results.
    """

    model_name: str
    waic: float
    waic_se: float
    is_best: bool = False
    components: list[ComponentSummary]


class FitSourceSummary(BaseModel):
    """
    Summary of source information.
    """

    source_id: str
    ra: float | None = None
    dec: float | None = None
    ra_hms: str | None = None
    dec_dms: str | None = None
    x: float | None = None
    y: float | None = None
    z: float | None = None
    ref_basename: str | None = None
    group_id: int | None = None


class FitJobSummaryResponse(BaseModel):
    """
    Detailed scientific summary of a completed fit job.
    """

    job_id: str
    created_at: str | None = None  # ISO format string or datetime
    best_model_name: str | None = None
    source: FitSourceSummary | None = None
    results: list[ModelSummary]
