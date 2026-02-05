from fastapi import APIRouter
from app.dependencies import settingDep, clearBoxDep, groupBoxDep
from app.schemas.overview import GrismFootprintItem, ClearImageFiltersResponse
from jwstnoobfriend.navigation import CompoundFootPrint

router = APIRouter(
    prefix="/overview",
    tags=["overview"],
)

@router.get(
    '/grism_footprints',
    description="Get the grism footprints grouped by pointings.",
    response_model=list[GrismFootprintItem],
)
async def grism_footprints(
    group_box: groupBoxDep,
    settings: settingDep,
):
    grism_stage = settings.grism_products_stage
    footprint_list = []
    for i, box in group_box.items():
        footprint = CompoundFootPrint(footprints=list(box.footprints(stage=grism_stage).values()))
        footprint_list.append({
            "id": i, # 1-based index for front-end, see startup.py
            "footprint": footprint,
            "meta": {
                "included_files": box.basenames
            }
        })
    return footprint_list
    
    

@router.get(
    '/clear_image_filters',
    description="Get the available filters of the clear images.",
    response_model=ClearImageFiltersResponse,
)
async def clear_image_filters(
    clear_box: clearBoxDep,
):
    filter_list = list(clear_box.filters.values())
    return {"filters": sorted(list(set(filter_list)))}
