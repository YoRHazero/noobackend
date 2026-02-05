from typing import Any
from fastapi import status
from pydantic import BaseModel, Field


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
