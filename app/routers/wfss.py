from fastapi import APIRouter, Request, HTTPException, Query, Response, BackgroundTasks
from app.dependencies import (
    grismBoxDep,
    settingDep,
    grismOffsetDep,
    groupBoxDep,
    get_grism_offset,
    emissionMaskDep,
)
from app.schemas.wfss import (
    ArrayBufferResponses,
    GrismOffsetResponse,
    PercentileFluxResponse,
    EmissionMaskRegionsResponse,
)
import numpy as np
from typing import Annotated

import logging

logger = logging.getLogger("noobackend.routers.wfss")

router = APIRouter(
    prefix="/wfss",
    tags=["wfss"],
)


@router.get(
    "/grism_offset/{group_id}",
    response_model=GrismOffsetResponse,
)
async def grism_offsets(
    group_id: int,
    basename: Annotated[
        str, Query(description="The basename of the grism image to get the offset for.")
    ],
    grism_offset: grismOffsetDep,
):
    return {
        "group_id": group_id,
        "basename": basename,
        "dx": grism_offset[0],
        "dy": grism_offset[1],
    }


@router.get(
    "/percentile_flux/{group_id}",
    response_model=PercentileFluxResponse,
)
async def percentile_flux(
    group_id: int,
    request: Request,
    group_boxes: groupBoxDep,
    settings: settingDep,
    roi_x: Annotated[
        int | None,
        Query(
            description="The x-coordinate of the left-top corner of the region of interest. If not provided, the entire image is used."
        ),
    ] = None,
    roi_y: Annotated[
        int | None,
        Query(
            description="The y-coordinate of the left-top corner of the region of interest. If not provided, the entire image is used."
        ),
    ] = None,
    roi_width: Annotated[
        int | None,
        Query(
            description="The width of the region of interest. If not provided, the entire image is used."
        ),
    ] = None,
    roi_height: Annotated[
        int | None,
        Query(
            description="The height of the region of interest. If not provided, the entire image is used."
        ),
    ] = None,
    percentage: Annotated[
        list[float] | float | None,
        Query(
            description="The percentile(s) to compute (0-100). If not provided, defaults to calculate by step of 0.1."
        ),
    ] = None,
):
    # time0 = time.perf_counter()
    ## Input Verification
    if group_id not in group_boxes:
        raise HTTPException(status_code=404, detail=f"Group ID {group_id} is invalid.")
    if not (
        all(v is None for v in [roi_x, roi_y, roi_width, roi_height])
        or all(v is not None for v in [roi_x, roi_y, roi_width, roi_height])
    ):
        raise HTTPException(
            status_code=400,
            detail="Either provide all of roi_x, roi_y, roi_width, roi_height, or none of them.",
        )

    grism_stage = settings.grism_products_stage
    grism_box = group_boxes[group_id]
    # time1 = time.perf_counter()
    # logger.info(f"Time to get grism box for group {group_id}: {(time1 - time0)*1000:.4f} ms.")
    ## Gather Data
    if roi_x is None:
        data_list = [grism_info[grism_stage].data for grism_info in grism_box.info_list]
        # time2 = time.perf_counter()
        # logger.info(f"Time to gather full image data for group {group_id}: {(time2 - time1)*1000:.4f} ms.")
    else:
        data_array = np.full((len(grism_box.info_list), roi_height, roi_width), np.nan)
        for i, grism_info in enumerate(grism_box.info_list):
            # time_loop_0 = time.perf_counter()
            data = grism_info[grism_stage].data
            # time_loop_1 = time.perf_counter()
            # logger.info(f"Time to access data for image {grism_info.basename} in group {group_id}: {(time_loop_1 - time_loop_0)*1000:.4f} ms.")
            grism_offset = get_grism_offset(
                ref_basename=grism_box[0].basename,
                basename=grism_info.basename,
                request=request,
                grism_box=grism_box,
            )
            x_start = roi_x + grism_offset[0]
            y_start = roi_y + grism_offset[1]
            x_end = x_start + roi_width
            y_end = y_start + roi_height
            if (
                x_start >= data.shape[1]
                or y_start >= data.shape[0]
                or x_end <= 0
                or y_end <= 0
            ):
                continue
            x_start_clipped = max(0, x_start)
            y_start_clipped = max(0, y_start)
            x_end_clipped = min(data.shape[1], x_end)
            y_end_clipped = min(data.shape[0], y_end)
            data_slice_y_start = y_start_clipped - y_start
            data_slice_y_end = y_end_clipped - y_start
            data_slice_x_start = x_start_clipped - x_start
            data_slice_x_end = x_end_clipped - x_start
            # time_loop_2 = time.perf_counter()
            # logger.info(f"Time to compute clipping for image {grism_info.basename} in group {group_id}: {(time_loop_2 - time_loop_1)*1000:.4f} ms.")
            data_array[
                i,
                data_slice_y_start:data_slice_y_end,
                data_slice_x_start:data_slice_x_end,
            ] = data[y_start_clipped:y_end_clipped, x_start_clipped:x_end_clipped]
            # time_loop_3 = time.perf_counter()
            # logger.info(f"Time to assign ROI data for image {grism_info.basename} in group {group_id}: {(time_loop_3 - time_loop_2)*1000:.4f} ms.")
        # time2 = time.perf_counter()
        # logger.info(f"Time to gather ROI image data for group {group_id}: {(time2 - time1)*1000:.4f} ms.")
        data_list = data_array
    ## Calculate Percentiles
    if percentage is None:
        q = np.linspace(0, 100, 1001).tolist()
    elif isinstance(percentage, float):
        q = [percentage]
    else:
        q = percentage
    # time4 = time.perf_counter()
    percentiles = np.nanpercentile(data_list, q, axis=None)
    # time5 = time.perf_counter()
    # logger.info(f"Time to compute percentiles for group {group_id}: {(time5 - time4)*1000:.4f} ms.")
    return {
        "group_id": group_id,
        "percentiles": percentiles.tolist(),
        "q": q,
    }


@router.get(
    "/grism_data/",
    responses=ArrayBufferResponses.build(
        description="Get the grism image data as a binary array buffer."
    ),
)
async def grism_data(
    basename: Annotated[
        str, Query(description="The basename of the grism image to retrieve.")
    ],
    grism_box: grismBoxDep,
    settings: settingDep,
):
    if basename not in grism_box:
        raise HTTPException(
            status_code=404, detail=f"Basename {basename} not found in the grism box."
        )
    grism_info = grism_box[basename]
    grism_stage = settings.grism_products_stage
    image_data = grism_info[grism_stage].data
    image_array = np.nan_to_num(image_data.astype(np.float16), nan=0.0)
    image_bytes = image_array.tobytes()
    headers = {
        "x-data-width": str(image_data.shape[1]),
        "x-data-height": str(image_data.shape[0]),
        "x-data-dtype": "float16",
    }
    return Response(
        content=image_bytes, media_type="application/octet-stream", headers=headers
    )


@router.get(
    "/grism_err/",
    responses=ArrayBufferResponses.build(
        description="Get the grism error data as a binary array buffer."
    ),
)
async def grism_err(
    basename: Annotated[
        str, Query(description="The basename of the grism image to retrieve.")
    ],
    grism_box: grismBoxDep,
    settings: settingDep,
):
    if basename not in grism_box:
        raise HTTPException(
            status_code=404, detail=f"Basename {basename} not found in the grism box."
        )
    grism_info = grism_box[basename]
    grism_stage = settings.grism_products_stage
    err_data = grism_info[grism_stage].err
    err_array = np.nan_to_num(err_data.astype(np.float16), nan=0.0)
    err_bytes = err_array.tobytes()
    headers = {
        "x-data-width": str(err_data.shape[1]),
        "x-data-height": str(err_data.shape[0]),
        "x-data-dtype": "float16",
    }
    return Response(
        content=err_bytes, media_type="application/octet-stream", headers=headers
    )


@router.get(
    "/emission_mask/{group_id}",
    responses=ArrayBufferResponses.build(
        description="Get the emission mask data as a binary array buffer."
    ),
)
def emission_mask(
    group_id: int,
    request: Request,
    mask_result: emissionMaskDep,
    background_tasks: BackgroundTasks,
):
    mask_data = mask_result["mask"]
    mask_bytes = mask_data.tobytes()

    # Schedule background preloading for next group_ids
    preloader = request.app.state.preloader
    background_tasks.add_task(preloader.schedule_preload, group_id)

    headers = {
        "x-data-x-start": str(mask_result["x_start"]),
        "x-data-x-end": str(mask_result["x_end"]),
        "x-data-y-start": str(mask_result["y_start"]),
        "x-data-y-end": str(mask_result["y_end"]),
        "x-mask-format": mask_result["dtype_str"],
        "x-mask-frames": str(mask_result["num_frames"]),
    }
    return Response(
        content=mask_bytes, media_type="application/octet-stream", headers=headers
    )


@router.get(
    "/emission_mask_regions/{group_id}",
    response_model=EmissionMaskRegionsResponse,
)
async def emission_mask_regions(
    group_id: int,
    mask_result: emissionMaskDep,
):
    """
    Analyze the emission mask and return regions with value > 0.
    For each connected region, returns the center and max value.
    """
    from scipy import ndimage

    mask_data = mask_result["mask"]
    x_start = mask_result["x_start"]
    y_start = mask_result["y_start"]

    # Create binary mask for connected component labeling
    binary_mask = mask_data > 0

    # Label connected regions
    labeled_array, num_features = ndimage.label(binary_mask)

    regions = []
    for region_id in range(1, num_features + 1):
        # Get mask for this region
        region_mask = labeled_array == region_id

        # Find value with max overlaps (population count) in this region
        region_values = mask_data[region_mask]

        # Find peak value by bit count
        unique_vals = np.unique(region_values)
        max_val = 0
        max_overlap = 0

        for val in unique_vals:
            if val == 0:
                continue
            # Python 3.10+ integer bit_count
            pop = int(val).bit_count()
            if pop > max_overlap:
                max_overlap = pop
                max_val = val
            elif pop == max_overlap:
                # Tie-break with higher integer value
                if val > max_val:
                    max_val = val

        # Find pixels with the best value (max overlap) in this region
        # Note: We use max_val here which is the specific bitmask with highest density
        val_mask = (mask_data == max_val) & region_mask

        # If max_val is 0 (shouldn't happen if region_mask has True), fallback to max int
        if max_val == 0:
            max_val = int(np.max(region_values))
            max_overlap = int(max_val).bit_count()
            val_mask = (mask_data == max_val) & region_mask

        # Get coordinates of max value pixels and compute their center
        coords = np.where(val_mask)
        if len(coords[0]) > 0:
            center_y = float(np.mean(coords[0])) + y_start
            center_x = float(np.mean(coords[1])) + x_start
        else:
            # Fallback to region center if something went wrong
            coords = np.where(region_mask)
            center_y = float(np.mean(coords[0])) + y_start
            center_x = float(np.mean(coords[1])) + x_start

        # Get area of the region
        area = int(np.sum(region_mask))

        regions.append(
            {
                "center_x": center_x,
                "center_y": center_y,
                "max_value": int(max_val),
                "max_overlap": max_overlap,
                "area": area,
            }
        )

    # Sort by max_overlap descending, then area
    regions.sort(key=lambda r: (r["max_overlap"], r["area"]), reverse=True)

    return {
        "group_id": group_id,
        "regions": regions,
    }
