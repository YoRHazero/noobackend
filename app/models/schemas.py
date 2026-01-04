from pydantic import BaseModel, Field
from enum import Enum
from typing import Literal, Annotated

from app.schemas import SourcePositionMeta

# ---------------------- Spectrum Extraction Parameters ---------------------- #
class FitRange(BaseModel):
    min: float
    max: float

class ExtractionParams(BaseModel):
    aperture_size: int = 5
    extract_mode: Literal['GRISMR', 'GRISMC'] = 'GRISMR'
    wavelength_range: FitRange | None = None
    
class SourceMetadata(SourcePositionMeta):
    source_id: str = Field(..., description="A unique identifier for the source being fitted.")
    
class ExtractionConfig(ExtractionParams, SourceMetadata):
    pass    
    
# ----------------------- Fit Parameters Configuration ----------------------- #
class BaseFitModel(BaseModel):
    id: int
    kind: str 
    name: str
    active: bool 
    range: FitRange
    color: str
    subtracted: bool 
    # Future Function Placeholder
    priors: None = None
    posterior: None = None

class FitLinearModel(BaseFitModel):
    kind: Literal["linear"]
    k: float
    b: float
    x0: float

class FitGaussianModel(BaseFitModel):
    kind: Literal["gaussian"]
    amplitude: float
    mu: float
    sigma: float

FitModel = Annotated[FitLinearModel | FitGaussianModel, Field(discriminator="kind")]

class FitConfiguration(BaseModel):
    model_name: str
    models: list[FitModel]

# ----------------------- Request and Response Schemas ----------------------- #
          
class FitComparisonRequest(BaseModel):
    """
    Request schema from the frontend to initiate a fitting comparison job.
    """
    extraction: ExtractionConfig
    configurations: list[FitConfiguration] # List of fitting model configurations to compare, if length 1, do single fit.
    
class SaveConfigData(BaseModel):
    """
    Data schema for saving individual fitting configuration results.
    """
    model_name: str = Field(..., description="The name of the fitting model configuration to save. e.g. 'Linear + Gaussian'")
    waic: float = Field(..., description="The WAIC value associated with this configuration.")
    trace_filename: str = Field(..., description="The filename where the fitting trace is stored in the temporary directory.")
    fitted_models: list[FitModel] = Field(..., description="The list of fitted models with their parameters.")
    
class SaveFitResultRequest(BaseModel):
    """
    Request schema for saving the fitting results after computation.
    """
    source_id: str = Field(..., description="A unique identifier for the source being fitted.")
    ra: float = Field(..., description="The right ascension of the source in degrees.")
    dec: float = Field(..., description="The declination of the source in degrees.")
    pixel_x: int = Field(..., description="The x-coordinate of the source in pixel coordinates, integer.")
    pixel_y: int = Field(..., description="The y-coordinate of the source in pixel coordinates, integer.")
    ref_basename: str = Field(..., description="The reference basename associated with the source.")
    
    best_model_name: str = Field(..., description="The name of the best fitting model configuration.")
    waic: dict[str, float] = Field(..., description="A dictionary mapping model names to their WAIC values.")
    waic_se: dict[str, float] = Field(..., description="A dictionary mapping model names to their WAIC standard errors.")
    results: dict[str, SaveConfigData] = Field(..., description="A dictionary mapping model names to their fitting results.")
    
class SingleFitResultResponse(BaseModel):
    """
    Response schema for a single fitting result.
    """
    model_name: str = Field(..., description="The name of the fitting model configuration.")
    waic: float = Field(..., description="The WAIC value associated with this configuration.")
    waic_se: float = Field(..., description="The WAIC standard error associated with this configuration.")
    fitted_models: list[FitModel] = Field(..., description="The list of fitted models with their parameters.")
    plot_url: str = Field(..., description="The URL to access the fitting plot image.")
    trace_filename: str = Field(..., description="The filename where the fitting trace is stored in the temporary directory.")
    
class FitResultPayload(BaseModel):
    """
    Payload schema for returning fitting results.
    """
    results: dict[str, SingleFitResultResponse] = Field(..., description="A dictionary mapping model names to their fitting results.")
    best_model_name: str | None = Field(None, description="The name of the best fitting model configuration, if available.")
    waic: dict[str, float] | None = Field(None, description="A dictionary mapping model names to their WAIC values, if available.")
    waic_se: dict[str, float] | None = Field(None, description="A dictionary mapping model names to their WAIC standard errors, if available.")

class JobStatus(str, Enum):
    """
    Enumeration of possible job statuses.
    """
    pending = "pending"
    processing = "processing"
    completed = "completed"
    failed = "failed"

class FitJobStatusResponse(BaseModel):
    """
    Response schema for checking the status of a fitting job.
    """
    job_id: str = Field(..., description="The unique identifier for the fitting job.")
    status: JobStatus = Field(..., description="The current status of the fitting job.")
    result: FitResultPayload | None = Field(None, description="The fitting result payload if the job is completed.")
    error: str | None = Field(None, description="The error message if the job failed.")