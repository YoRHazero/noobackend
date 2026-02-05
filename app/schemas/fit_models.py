from typing import Literal, Annotated
from enum import Enum
from pydantic import BaseModel, Field, model_validator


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
