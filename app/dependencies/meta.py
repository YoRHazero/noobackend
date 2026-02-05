from typing import Annotated
from fastapi import Depends, HTTPException, Query, Request
import logging
from app.schemas.source import SourcePositionMeta
from app.dependencies.core import groupBoxDep, grismBoxDep, settingDep
from app.dependencies.utils import complete_source_location_meta

logger = logging.getLogger("noobackend.dependencies.meta")


def get_ref_basename(
    group_boxes: groupBoxDep,
    grism_box: grismBoxDep,
    group_id: int | None = None,
    ref_basename: str | None = None,
) -> str | None:
    try:
        if ref_basename is None:
            if group_id is None:
                return None
            if group_id not in group_boxes:
                raise HTTPException(
                    status_code=404, detail=f"Group ID {group_id} is invalid."
                )
            group_box = group_boxes[group_id]
            ref_info = group_box[0]
            return ref_info.basename
        else:
            if ref_basename not in grism_box:
                raise HTTPException(
                    status_code=404,
                    detail=f"Basename {ref_basename} not found in the grism box.",
                )
            return ref_basename
    except Exception as e:
        logger.exception("Failed to get reference basename.", exc_info=e)
        raise HTTPException(status_code=500, detail="Failed to get reference basename.")


refBasenameDep = Annotated[str | None, Depends(get_ref_basename)]


def get_grism_offset(
    *,
    ref_basename: refBasenameDep,
    basename: str,
    request: Request,
    grism_box: grismBoxDep,
    ref_point: tuple[float, float] | None = None,
) -> tuple[int, int]:
    try:
        settings = request.app.state.settings
        grism_stage = settings.grism_products_stage
        if ref_basename is None:
            raise HTTPException(
                status_code=422,
                detail="Reference basename or group_id must be provided.",
            )
        if ref_basename not in grism_box:
            raise HTTPException(
                status_code=404,
                detail=f"Reference basename {ref_basename} not found in the grism box.",
            )
        cache_key = (ref_basename, basename, ref_point)
        grism_offset_cache = request.app.state.grism_offset_cache
        if cache_key in grism_offset_cache:
            return grism_offset_cache[cache_key]
        ref_info = grism_box[ref_basename]
        ref_wcs = ref_info[grism_stage].wcs
        if ref_point is None:
            ref_data_shape = ref_info[grism_stage].data.shape
            ref_point = (ref_data_shape[1] / 2, ref_data_shape[0] / 2)
        if basename not in grism_box:
            raise HTTPException(
                status_code=404,
                detail=f"Basename {basename} not found in the grism box.",
            )
        grism_info = grism_box[basename]
        grism_wcs = grism_info[grism_stage].wcs
        ref_world_to_detector = ref_wcs.get_transform("world", "detector")
        grism_detector_to_world = grism_wcs.get_transform("detector", "world")
        grism_ref_point_world = grism_detector_to_world(*ref_point, 3, 1)
        grism_ref_point_in_ref = ref_world_to_detector(*grism_ref_point_world)
        dx = grism_ref_point_in_ref[0] - ref_point[0]
        dy = grism_ref_point_in_ref[1] - ref_point[1]
        grism_offset_cache[cache_key] = (int(dx), int(dy))
        return (int(dx), int(dy))
    except Exception:
        logger.exception("Failed to calculate grism offset.")
        raise HTTPException(status_code=500, detail="Failed to calculate grism offset.")


grismOffsetDep = Annotated[tuple[int, int], Depends(get_grism_offset)]


def get_source_location_meta(
    settings: settingDep,
    grism_box: grismBoxDep,
    ref_basename: refBasenameDep,
    x: Annotated[
        float | None, Query(description="The x-coordinate in the detector frame.")
    ] = None,
    y: Annotated[
        float | None, Query(description="The y-coordinate in the detector frame.")
    ] = None,
    ra: Annotated[
        float | None, Query(description="The right ascension (RA) in degrees.")
    ] = None,
    dec: Annotated[
        float | None, Query(description="The declination (Dec) in degrees.")
    ] = None,
):
    if ref_basename is None:
        return SourcePositionMeta(
            ref_basename=None,
            x=x,
            y=y,
            ra=ra,
            dec=dec,
        )
    return complete_source_location_meta(
        settings=settings,
        grism_box=grism_box,
        ref_basename=ref_basename,
        ra=ra,
        dec=dec,
        x=x,
        y=y,
    )


sourceLocationMetaDep = Annotated[SourcePositionMeta, Depends(get_source_location_meta)]
