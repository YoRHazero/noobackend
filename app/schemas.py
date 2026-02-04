from pydantic import BaseModel, Field, model_validator
from jwstnoobfriend.navigation import CompoundFootPrint
from typing import Any, Literal, Annotated
from enum import Enum
from fastapi import status
from sqlmodel import SQLModel
from app.models.catalog import SourceCatalogBase


# --------------------------------- overview --------------------------------- #
class ClearImageFiltersResponse(BaseModel):
    filters: list[str] = Field(
        ..., description="The available filters of the clear images."
    )


class GrismFootprintMeta(BaseModel):
    included_files: list[str] = Field(
        ..., description="The basenames of the files included in the group."
    )


class GrismFootprintItem(BaseModel):
    id: int = Field(..., description="The group ID.")
    footprint: CompoundFootPrint = Field(
        ..., description="The grism footprint for the group."
    )
    meta: GrismFootprintMeta = Field(
        ..., description="Metadata for the grism footprint."
    )


# ----------------------------------- wfss ----------------------------------- #
class ArrayBufferResponses:
    @classmethod
    def build(
        cls,
        *,
        description: str,
        dtype: str = "float16",
        media_type: str = "application/octet-stream",
    ) -> dict[int, dict[str, Any]]:
        return {
            status.HTTP_200_OK: {
                "description": description,
                "content": {
                    media_type: {
                        "schema": {
                            "type": "string",
                            "format": "binary",
                        },
                    }
                },
                "headers": {
                    "x-data-width": {
                        "description": "The width of the data array.",
                        "schema": {"type": "integer"},
                    },
                    "x-data-height": {
                        "description": "The height of the data array.",
                        "schema": {"type": "integer"},
                    },
                    "x-data-dtype": {
                        "description": "The data type of the array.",
                        "schema": {"type": "string", "example": dtype},
                    },
                },
            },
            status.HTTP_404_NOT_FOUND: {
                "description": "Basename not found in the grism box.",
            },
        }


class GrismOffsetResponse(BaseModel):
    group_id: int = Field(..., description="The group ID.")
    basename: str = Field(..., description="The basename of the grism image.")
    dx: int = Field(
        ...,
        description="The x-offset of the grism image relative to \
        the reference grism image in the group. The (x, y) of this grism image is \
        approximately located at (x+dx, y+dy) in the first grism image of the group.",
    )
    dy: int = Field(
        ...,
        description="The y-offset of the grism image relative to \
        the reference grism image in the group. The (x, y) of this grism image is \
        approximately located at (x+dx, y+dy) in the first grism image of the group.",
    )


class PercentileFluxResponse(BaseModel):
    group_id: int = Field(..., description="The group ID.")
    percentiles: list[float] = Field(
        ..., description="The computed percentile flux values."
    )
    q: list[float] = Field(
        ..., description="The percentiles corresponding to the computed flux values."
    )


class EmissionMaskRegionItem(BaseModel):
    center_x: float = Field(..., description="The x-coordinate of the region center.")
    center_y: float = Field(..., description="The y-coordinate of the region center.")
    max_value: int = Field(..., description="The maximum value in this region.")
    max_overlap: int = Field(
        ..., description="The maximum number of overlapping frames in this region."
    )
    area: int = Field(..., description="The area (pixel count) of this region.")


class EmissionMaskRegionsResponse(BaseModel):
    group_id: int = Field(..., description="The group ID.")
    regions: list[EmissionMaskRegionItem] = Field(
        ...,
        description="List of emission mask regions with their centers and max values.",
    )


# ----------------------------------- Image ---------------------------------- #
class PngResponse:
    @classmethod
    def build(cls, *, description: str) -> dict[int, dict[str, Any]]:
        return {
            status.HTTP_200_OK: {
                "description": description,
                "content": {
                    "image/png": {
                        "schema": {
                            "type": "string",
                            "format": "binary",
                        },
                    }
                },
            },
            status.HTTP_404_NOT_FOUND: {
                "description": "The requested resource was not found.",
            },
            status.HTTP_400_BAD_REQUEST: {
                "description": "The request parameters were invalid.",
            },
        }


class CounterpartMetaResponse:
    @classmethod
    def build(cls, *, description: str) -> dict[int, dict[str, Any]]:
        return {
            status.HTTP_200_OK: {
                "description": description,
                "content": {
                    "application/json": {
                        "example": ["F277W", "F356W", "F444W"],
                    }
                },
            },
        }


class CounterpartFootprintResponse(BaseModel):
    group_id: int = Field(..., description="The group ID.")
    footprint: CompoundFootPrint = Field(
        ..., description="The footprint of the counterpart image."
    )


class CounterpartCutoutResponse(BaseModel):
    cutout_shape: tuple[int, int] = Field(
        ..., description="The shape of the cutout (height, width)."
    )
    cutout_data: list[list[float]] = Field(
        ..., description="The 2D array data of the cutout."
    )
    filter: str = Field(..., description="The filter of the clear image.")
    group_id: int = Field(..., description="The group ID.")


# ---------------------------------- source ---------------------------------- #
class WorldSource(BaseModel):
    type: Literal["world"] = "world"
    ref_basename: str
    ra: float
    dec: float


class DetectorSource(BaseModel):
    type: Literal["detector"] = "detector"
    x: float
    y: float
    ref_basename: str


SourceLocation = Annotated[WorldSource | DetectorSource, Field(discriminator="type")]


class SourcePositionMeta(BaseModel):
    ref_basename: str = Field(
        ..., description="The reference basename associated with the source."
    )
    x: float = Field(..., description="The x-coordinate in the detector frame.")
    y: float = Field(..., description="The y-coordinate in the detector frame.")
    ra: float = Field(..., description="The right ascension (RA) in degrees.")
    dec: float = Field(..., description="The declination (Dec) in degrees.")
    group_id: int = Field(None, description="The group ID if applicable.")
    z: float | None = Field(
        None, description="The redshift of the source, if available."
    )


class SourcePositionResponse(SourcePositionMeta):
    ra_hms: str = Field(
        ..., description="The right ascension (RA) in 'hh:mm:ss.sss' format."
    )
    dec_dms: str = Field(
        ..., description="The declination (Dec) in '±dd:mm:ss.ss' format."
    )


class DispersionTraceResponse(BaseModel):
    group_id: int = Field(..., description="The group ID.")
    ref_basename: str = Field(..., description="The basename of the grism image.")
    input_x: float = Field(
        ..., description="The input x-coordinate in the detector frame."
    )
    input_y: float = Field(
        ..., description="The input y-coordinate in the detector frame."
    )
    wavelengths: list[float] = Field(
        ..., description="The wavelengths along the dispersion trace (in microns)."
    )
    trace_xs: list[float] = Field(
        ...,
        description="The x-coordinates along the dispersion trace in the detector frame.",
    )
    trace_ys: list[float] = Field(
        ...,
        description="The y-coordinates along the dispersion trace in the detector frame.",
    )
    mean_pixel_scale: float = Field(
        ...,
        description="The mean pixel scale along the dispersion trace (in arcseconds/pixel).",
    )


class ExtractedSpectrumResponse(BaseModel):
    covered: bool = Field(
        ...,
        description="Whether the input (x, y) has spectrum covered by the grism image.",
    )
    wavelength: list[float] = Field(
        ...,
        description="The wavelengths of the extracted spectrum (in microns, observed frame).",
    )
    spectrum_2d: list[list[float]] = Field(
        ...,
        description="The 2D array of the extracted spectrum (rows correspond to spatial positions, columns correspond to wavelengths).",
    )
    error_2d: list[list[float]] = Field(
        ...,
        description="The 2D array of the errors associated with the extracted spectrum.",
    )


# ------------------------------------ Fit ----------------------------------- #
class WaveRange(BaseModel):
    min: float
    max: float

    @model_validator(mode="after")
    def check_range(self):
        if self.min == self.max:
            raise ValueError("The 'min' and 'max' values of WaveRange cannot be equal.")
        if self.min > self.max:
            # Exchange to ensure min is less than max
            self.min, self.max = self.max, self.min
        return self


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


class PriorType(str, Enum):
    Uniform = "Uniform"
    Normal = "Normal"
    TruncatedNormal = "TruncatedNormal"
    Fixed = "Fixed"
    Deterministic = "Deterministic"


class BaseFitPrior(BaseModel):
    type: PriorType


class UniformPrior(BaseFitPrior):
    type: Literal[PriorType.Uniform] = PriorType.Uniform
    lower: float
    upper: float


class NormalPrior(BaseFitPrior):
    type: Literal[PriorType.Normal] = PriorType.Normal
    mu: float
    sigma: float


class TruncatedNormalPrior(BaseFitPrior):
    type: Literal[PriorType.TruncatedNormal] = PriorType.TruncatedNormal
    mu: float
    sigma: float
    lower: float | None = None
    upper: float | None = None


class FixedPrior(BaseFitPrior):
    type: Literal[PriorType.Fixed] = PriorType.Fixed
    value: float


class DeterministicPrior(BaseFitPrior):
    type: Literal[PriorType.Deterministic] = PriorType.Deterministic
    mode: Literal["add", "multiply"]
    value: float
    refModelId: int
    refParam: str | None = None


FitPrior = Annotated[
    UniformPrior | NormalPrior | TruncatedNormalPrior | FixedPrior | DeterministicPrior,
    Field(discriminator="type"),
]


class FitGenericModel(BaseModel):
    id: int
    kind: str
    name: str
    active: bool
    range: WaveRange
    color: str
    subtracted: bool
    # Future Function Placeholder
    posterior: None = None


class LinearPriors(BaseModel):
    k: FitPrior | None = None
    b: FitPrior | None = None


class FitLinearModel(FitGenericModel):
    kind: Literal["linear"]
    k: float
    b: float
    x0: float
    priors: LinearPriors | None = None


class GaussianPriors(BaseModel):
    amplitude: FitPrior | None = None
    mu: FitPrior | None = None
    sigma: FitPrior | None = None


class FitGaussianModel(FitGenericModel):
    kind: Literal["gaussian"]
    amplitude: float
    mu: float
    sigma: float
    priors: GaussianPriors | None = None


FitModel = Annotated[FitLinearModel | FitGaussianModel, Field(discriminator="kind")]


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
    plot_file_url: str = Field(
        ..., description="The URL of the fitting plot saved in assets."
    )
    plot_posterior_url: str = Field(
        ..., description="The URL of the posterior plot saved in assets."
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
    model_comparison_plot_url: str = Field(
        ..., description="The URL of the model comparison plot, if applicable."
    )


class JobStatus(str, Enum):
    """
    Enumeration of possible job statuses.
    """

    pending = "pending"
    processing = "processing"
    completed = "completed"
    failed = "failed"


class FitJobStatusResponse(BaseModel):
    job_id: str = Field(..., description="The unique identifier for the fitting job.")
    status: JobStatus = Field(..., description="The current status of the fitting job.")
    result: FitResultPayload | None = Field(
        default=None, description="The fitting results if the job is completed."
    )
    error: str | None = Field(
        default=None, description="The error message if the job failed."
    )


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


class PlotConfiguration(BaseModel):
    show_subtracted_models: bool = True
    show_posterior_predictive: bool = True
    show_individual_models: bool = True
    x_min: float | None = None
    x_max: float | None = None
    y_min: float | None = None
    y_max: float | None = None
    theme: str | None = None
