from fastapi import APIRouter, Request, HTTPException, Query, Response, BackgroundTasks
from app.dependencies import clearBoxDep
from app.schemas.image import (
    CounterpartCutoutResponse,
    CounterpartFootprintResponse,
    PngResponse,
    CounterpartMetaResponse,
)
import numpy as np
import warnings
from typing import Annotated
from PIL import Image
import io
from app.dependencies import counterpartDep
from jwstnoobfriend.navigation import FootPrint

router = APIRouter(
    prefix="/image",
    tags=["image"],
)


@router.get(
    "/counterpart_meta/",
    response_model=list[str],
    responses=CounterpartMetaResponse.build(
        description="The available filters of the clear images."
    ),
)
async def counterpart_meta(
    clear_box: clearBoxDep,
):
    return sorted(list(set(clear_box.filters.values())), key=lambda x: int(x[1:-1]))


@router.get(
    "/counterpart_image/{group_id}",
    responses=PngResponse.build(description="The RGB counterpart image in PNG format."),
)
async def counterpart_png(
    group_id: int,
    r: Annotated[
        str,
        Query(
            description="The rgb filter of the clear image, e.g., r: F444W. The alphabetic part must be uppercase."
        ),
    ],
    g: Annotated[
        str,
        Query(
            description="The rgb filter of the clear image, e.g., g: F356W. The alphabetic part must be uppercase."
        ),
    ],
    b: Annotated[
        str,
        Query(
            description="The rgb filter of the clear image, e.g., b: F277W. The alphabetic part must be uppercase."
        ),
    ],
    counterpart_result: counterpartDep,
    pmin: Annotated[
        float, Query(description="The lower percentile for image stretching.")
    ] = 1.0,
    pmax: Annotated[
        float, Query(description="The upper percentile for image stretching.")
    ] = 99.0,
):
    counterpart_array = counterpart_result["result"]
    for filter in [r, g, b]:
        if filter not in counterpart_array:
            raise HTTPException(
                status_code=404,
                detail=f"Filter {filter} not found in the counterpart result.",
            )

    # if all three filters are the same, create a grayscale image
    if r == g == b:
        image_data = counterpart_array[r]
        stacked_image_data = np.nanmedian(image_data, axis=0)
        if np.all(np.isnan(stacked_image_data)):
            img8 = np.zeros_like(stacked_image_data, dtype=np.uint8)
        else:
            vmin, vmax = np.nanpercentile(stacked_image_data, [pmin, pmax])
            normed_image = np.clip((stacked_image_data - vmin) / (vmax - vmin), 0, 1)
            img8 = (np.nan_to_num(normed_image, nan=0.0) * 255).astype(np.uint8)
        img = Image.fromarray(img8, mode="L")
        buf = io.BytesIO()
        img.save(buf, format="PNG")
        buf.seek(0)
        return Response(content=buf.getvalue(), media_type="image/png")
    else:
        stacked_image_list = []
        for filter in [r, g, b]:
            image_data = counterpart_array[filter]
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", category=RuntimeWarning)
                stacked_image_data = np.nanmedian(image_data, axis=0)
                stacked_image_list.append(stacked_image_data)
        try:
            rgb_data = np.stack(stacked_image_list, axis=-1)
        except ValueError:
            raise HTTPException(
                status_code=500,
                detail="Error stacking the RGB images. The shape of the input images might not match.",
            )
        if np.all(np.isnan(rgb_data)):
            img8 = np.zeros_like(rgb_data[:, :, 0], dtype=np.uint8)
            img = Image.fromarray(img8, mode="L")
        else:
            vmin, vmax = np.nanpercentile(rgb_data, [pmin, pmax])
            normed_image = np.clip((rgb_data - vmin) / (vmax - vmin), 0, 1)
            img8 = (np.nan_to_num(normed_image, nan=0.0) * 255).astype(np.uint8)
            img = Image.fromarray(img8, mode="RGB")
        buf = io.BytesIO()
        img.save(buf, format="PNG")
        buf.seek(0)
        return Response(content=buf.getvalue(), media_type="image/png")


@router.get(
    "/counterpart_footprint/{group_id}",
    response_model=CounterpartFootprintResponse,
)
async def counterpart_footprint(
    group_id: int,
    counterpart_result: counterpartDep,
    request: Request,
    background_tasks: BackgroundTasks,
):
    footprint = counterpart_result["footprint"]

    # Schedule background preloading for next group_ids
    preloader = request.app.state.preloader
    background_tasks.add_task(preloader.schedule_preload, group_id)

    return {
        "group_id": group_id,
        "footprint": footprint,
    }


@router.get(
    "/counterpart_cutout/{group_id}",
    response_model=CounterpartCutoutResponse,
)
async def counterpart_cutout_png(
    group_id: int,
    filter: Annotated[
        str,
        Query(
            description="The filter of the clear image, e.g., F115W. The alphabetic part must be uppercase."
        ),
    ],
    x0: Annotated[
        int, Query(description="The x-coordinate of the cutout top-left corner.")
    ],
    y0: Annotated[
        int, Query(description="The y-coordinate of the cutout top-left corner.")
    ],
    width: Annotated[int, Query(description="The width of the cutout.")],
    height: Annotated[int, Query(description="The height of the cutout.")],
    counterpart_result: counterpartDep,
):
    counterpart_array = counterpart_result["result"]
    footprint: FootPrint = counterpart_result["footprint"]
    ## Adjust x0, y0 based on footprint reference point
    x_ref, y_ref = footprint.vertex_marker[
        0
    ]  # The (0, 0) point in the counterpart image corresponds to this point in the grism image
    x0 -= int(x_ref)
    y0 -= int(y_ref)
    if filter not in counterpart_array:
        raise HTTPException(
            status_code=404,
            detail=f"Filter {filter} not found in the counterpart result.",
        )
    image_data = counterpart_array[filter]
    stacked_image_data = np.nanmedian(image_data, axis=0)

    x0_clipped = np.clip(x0, 0, stacked_image_data.shape[1] - 1)
    y0_clipped = np.clip(y0, 0, stacked_image_data.shape[0] - 1)
    x1_clipped = np.clip(x0 + width, 0, stacked_image_data.shape[1])
    y1_clipped = np.clip(y0 + height, 0, stacked_image_data.shape[0])
    if x0_clipped >= x1_clipped or y0_clipped >= y1_clipped:
        raise HTTPException(status_code=400, detail="Invalid cutout shape or position.")
    sub = stacked_image_data[y0_clipped:y1_clipped, x0_clipped:x1_clipped].astype(
        np.float32
    )
    sub = np.nan_to_num(sub, nan=0.0)
    return {
        "cutout_shape": sub.shape,
        "cutout_data": sub.tolist(),
        "filter": filter,
        "group_id": group_id,
    }
