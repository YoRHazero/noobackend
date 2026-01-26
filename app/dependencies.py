from typing import Annotated
from collections.abc import Generator
from sqlmodel import Session
from fastapi import Depends, Request, HTTPException, Query, Body
from jwstnoobfriend.navigation import FileBox

from app.config import EnvironmentSettings
from app.schemas import SourcePositionMeta, FitBodyRequest
from app.database import get_catalog_engine, get_cache_engine
import logging

logger = logging.getLogger("noobackend.dependencies")


def get_settings(request: Request) -> EnvironmentSettings:
    return request.app.state.settings


settingDep = Annotated[EnvironmentSettings, Depends(get_settings)]


def get_clear_box(request: Request) -> FileBox:
    return request.app.state.clear_box


clearBoxDep = Annotated[FileBox, Depends(get_clear_box)]


def get_grism_box(request: Request) -> FileBox:
    return request.app.state.grism_box


grismBoxDep = Annotated[FileBox, Depends(get_grism_box)]


def get_box_group(request: Request) -> dict[int, FileBox]:
    return request.app.state.box_group


groupBoxDep = Annotated[dict[int, FileBox], Depends(get_box_group)]


def get_ref_basename(
    group_boxes: groupBoxDep,
    grism_box: grismBoxDep,
    group_id: int | None = None,
    ref_basename: str | None = None,
) -> str:
    try:
        if ref_basename is None:
            if group_id is None:
                raise HTTPException(
                    status_code=422,
                    detail="Either ref_basename or group_id must be provided.",
                )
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


refBasenameDep = Annotated[str, Depends(get_ref_basename)]


def get_counterpart_result(
    request: Request,
    clear_box: clearBoxDep,
    grism_box: grismBoxDep,
    ref_basename: refBasenameDep,
) -> dict:
    grism_info = grism_box[ref_basename]
    settings = request.app.state.settings
    stage_grism = settings.grism_products_stage
    stage_clear = settings.clear_products_stage
    counterpart_cache = request.app.state.counterpart_cache

    if ref_basename in counterpart_cache:
        counterpart_result = counterpart_cache[ref_basename]
    else:
        try:
            counterpart_result = clear_box.counterpart(
                grism_info=grism_info,
                stage_grism=stage_grism,
                stage_image=stage_clear,
            )
        except Exception as e:
            logger.exception("Failed to calculate counterpart.", exc_info=e)
            raise HTTPException(
                status_code=500, detail="Failed to calculate counterpart."
            )
        counterpart_cache[ref_basename] = counterpart_result
    return counterpart_result


counterpartDep = Annotated[dict, Depends(get_counterpart_result)]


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


def complete_source_location_meta(
    settings: EnvironmentSettings,
    grism_box: FileBox,
    ref_basename: str,
    ra: float | None,
    dec: float | None,
    x: float | None,
    y: float | None,
):
    if (ra is None) ^ (dec is None):
        raise HTTPException(
            status_code=422, detail="Both RA and Dec must be provided together."
        )
    if (x is None) ^ (y is None):
        raise HTTPException(
            status_code=422,
            detail="Both x and y coordinates must be provided together.",
        )
    has_world = ra is not None and dec is not None
    has_detector = x is not None and y is not None
    if not has_world and not has_detector:
        raise HTTPException(
            status_code=422,
            detail="Either world coordinates (RA/Dec) or detector coordinates (x/y) must be provided.",
        )
    grism_stage = settings.grism_products_stage
    grism_info = grism_box[ref_basename]
    wcs = grism_info[grism_stage].wcs
    if has_world:
        x_det, y_det, *_ = wcs.get_transform("world", "detector")(ra, dec, 3, 1)
        if has_detector:
            if abs(x - x_det) > 1 or abs(y - y_det) > 1:
                raise HTTPException(
                    status_code=422,
                    detail="Provided world coordinates (RA/Dec) and detector coordinates (x/y) are inconsistent.",
                )
        x = x_det
        y = y_det
        return SourcePositionMeta(
            ref_basename=ref_basename,
            x=x,
            y=y,
            ra=ra,
            dec=dec,
        )
    else:
        ra_world, dec_world, *_ = wcs.get_transform("detector", "world")(x, y, 3, 1)
        return SourcePositionMeta(
            ref_basename=ref_basename,
            x=x,
            y=y,
            ra=ra_world,
            dec=dec_world,
        )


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


def get_fit_body(
    settings: settingDep,
    grism_box: grismBoxDep,
    group_boxes: groupBoxDep,
    fit_body: Annotated[FitBodyRequest, Body(...)],
):
    fit_body = fit_body.model_copy(deep=True)
    ## Validate the Fit Body Request
    if len(fit_body.fit) == 0:
        raise HTTPException(
            status_code=422,
            detail="At least one fit configuration must be provided in the fit body.",
        )

    for fit_config in fit_body.fit:
        if len([model for model in fit_config.models if model.active]) == 0:
            raise HTTPException(
                status_code=422,
                detail="At least one active fit model must be provided in each fit configuration.",
            )
    extraction = fit_body.extraction
    # Complete the source location meta
    source_input = extraction.source_meta
    if source_input.ref_basename is None:
        if source_input.group_id is None:
            raise HTTPException(
                status_code=422,
                detail="Either ref_basename or group_id must be provided in source_meta.",
            )
        if source_input.group_id not in group_boxes:
            raise HTTPException(
                status_code=404, detail=f"Group ID {source_input.group_id} is invalid."
            )
        group_box = group_boxes[source_input.group_id]
        ref_info = group_box[0]
        source_input.ref_basename = ref_info.basename
    source_meta = complete_source_location_meta(
        settings=settings,
        grism_box=grism_box,
        ref_basename=source_input.ref_basename,
        ra=source_input.ra,
        dec=source_input.dec,
        x=source_input.x,
        y=source_input.y,
    )
    ## Update the source meta in extraction
    source_input.ref_basename = source_meta.ref_basename
    source_input.x = source_meta.x
    source_input.y = source_meta.y
    source_input.ra = source_meta.ra
    source_input.dec = source_meta.dec
    extraction.source_meta = source_input
    fit_body.extraction = extraction
    return fit_body


fitBodyDep = Annotated[FitBodyRequest, Depends(get_fit_body)]

# ------------------------- SQL Session Dependencies ------------------------- #


def get_cache_session() -> Generator[Session, None, None]:
    engine = get_cache_engine()
    with Session(engine) as session:
        yield session


cacheSessionDep = Annotated[Session, Depends(get_cache_session)]


def get_catalog_session() -> Generator[Session, None, None]:
    engine = get_catalog_engine()
    with Session(engine) as session:
        yield session


catalogSessionDep = Annotated[Session, Depends(get_catalog_session)]
