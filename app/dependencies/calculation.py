from typing import Annotated
from fastapi import Depends, HTTPException, Request
import logging
import numpy as np
from jwstnoobfriend.extraction import NoobCutout
from jwstnoobfriend.extraction.detector import (
    create_emission_mask,
    filter_dilated_mask,
    subtract_continuum,
)

from app.dependencies.core import clearBoxDep, grismBoxDep, groupBoxDep
from app.dependencies.meta import refBasenameDep

logger = logging.getLogger("noobackend.dependencies.calculation")


def get_counterpart_result(
    request: Request,
    clear_box: clearBoxDep,
    grism_box: grismBoxDep,
    ref_basename: refBasenameDep,
) -> dict:
    if ref_basename is None:
        raise HTTPException(status_code=422, detail="Ref basename is invalid.")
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


def get_emission_mask_result(
    request: Request,
    group_boxes: groupBoxDep,
    group_id: int,
) -> dict:
    """Get emission mask from cache or compute on-demand if not cached."""
    if group_id not in group_boxes:
        raise HTTPException(status_code=404, detail=f"Group ID {group_id} is invalid.")

    emission_mask_cache = request.app.state.emission_mask_cache
    if group_id in emission_mask_cache:
        return emission_mask_cache[group_id]

    # Not cached - compute on demand
    settings = request.app.state.settings
    grism_stage = settings.grism_products_stage
    group_box = group_boxes[group_id]

    ref_info = group_box[0]
    ref_cover = ref_info[grism_stage]

    ref_cutout = NoobCutout(
        target_wcs=ref_cover.wcs,
        x_bounds=(-100, ref_cover.data.shape[1] + 100),
        y_bounds=(-100, ref_cover.data.shape[0] + 100),
    )

    x_size = ref_cutout.x_bounds[1] - ref_cutout.x_bounds[0]
    y_size = ref_cutout.y_bounds[1] - ref_cutout.y_bounds[0]

    # Determine dtype based on number of frames
    num_frames = len(group_box)
    if num_frames <= 8:
        dtype = np.uint8
        dtype_str = "uint8"
    elif num_frames <= 16:
        dtype = np.uint16
        dtype_str = "uint16"
    elif num_frames <= 32:
        dtype = np.uint32
        dtype_str = "uint32"
    else:
        dtype = np.uint32
        dtype_str = "uint32"

    mask_array = np.zeros((y_size, x_size), dtype=dtype)

    for i, grism_info in enumerate(group_box.info_list):
        if i >= 32:
            break  # Limit to 32 frames for bitmask safety

        cover = grism_info[grism_stage]
        emission_only, _ = subtract_continuum(
            cover.data, lam=1.0e4, p=0.05, pupil="GRISMR"
        )
        emission_only_reprojected = ref_cutout.get_cutout(
            emission_only, wcs=cover.wcs, extract_type="GRISM", method="reproject"
        )
        emission_mask = create_emission_mask(emission_only_reprojected)
        final_mask = filter_dilated_mask(emission_mask)

        # Add bit for this frame
        bit_val = dtype(1 << i)
        mask_array |= (final_mask > 0).astype(dtype) * bit_val

    result = {
        "mask": mask_array,
        "x_start": ref_cutout.x_bounds[0],
        "x_end": ref_cutout.x_bounds[1],
        "y_start": ref_cutout.y_bounds[0],
        "y_end": ref_cutout.y_bounds[1],
        "num_frames": num_frames,
        "dtype_str": dtype_str,
    }
    emission_mask_cache[group_id] = result
    return result


emissionMaskDep = Annotated[dict, Depends(get_emission_mask_result)]
