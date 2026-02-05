from typing import Literal, Annotated
from pydantic import BaseModel, Field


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
    ref_basename: str | None = Field(
        None, description="The reference basename associated with the source."
    )
    x: float | None = Field(None, description="The x-coordinate in the detector frame.")
    y: float | None = Field(None, description="The y-coordinate in the detector frame.")
    ra: float | None = Field(None, description="The right ascension (RA) in degrees.")
    dec: float | None = Field(None, description="The declination (Dec) in degrees.")
    group_id: int | None = Field(None, description="The group ID if applicable.")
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
