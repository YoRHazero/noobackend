from typing import Annotated
from fastapi import Body, Depends, HTTPException
from app.schemas.fit import FitBodyRequest
from app.dependencies.core import grismBoxDep, groupBoxDep, settingDep
from app.dependencies.utils import complete_source_location_meta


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
