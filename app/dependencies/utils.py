from fastapi import HTTPException
from jwstnoobfriend.navigation import FileBox
from app.config import EnvironmentSettings
from app.schemas.source import SourcePositionMeta


def complete_source_location_meta(
    settings: EnvironmentSettings,
    grism_box: FileBox,
    ref_basename: str,
    ra: float | None,
    dec: float | None,
    x: float | None,
    y: float | None,
) -> SourcePositionMeta:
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
