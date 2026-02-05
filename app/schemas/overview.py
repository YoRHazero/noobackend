from pydantic import BaseModel, Field
from jwstnoobfriend.navigation import CompoundFootPrint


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
