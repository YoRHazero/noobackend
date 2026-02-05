from typing import Any
from fastapi import status
from pydantic import BaseModel, Field
from jwstnoobfriend.navigation import CompoundFootPrint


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
