from pydantic import BaseModel, ConfigDict, Field
import numpy as np
import arviz as az
from app.schemas.fit import FitConfiguration


class PlotData(BaseModel):
    model_config = ConfigDict(arbitrary_types_allowed=True)

    # Spectral Data
    wave: np.ndarray
    flux: np.ndarray
    err: np.ndarray
    spectrum_2d: np.ndarray | None

    # Fit Results
    fit_configuration: FitConfiguration
    trace: az.InferenceData | dict[str, az.InferenceData]

    # Plotting Options
    subtract_model_list: list[str] = Field(default_factory=list)
    best_model_name: str | None = None
