from fastapi import APIRouter, Query, HTTPException
from typing import Annotated, Literal
from app.dependencies import (
    settingDep,
    grismBoxDep,
    sourceLocationMetaDep,
    refBasenameDep,
)
from app.schemas.source import (
    DispersionTraceResponse,
    ExtractedSpectrumResponse,
    SourcePositionResponse,
)
import numpy as np
from astropy.coordinates import SkyCoord
import warnings
from astroquery.ipac.ned import Ned
import astropy.units as u
import urllib.parse
import logging
logger = logging.getLogger("noobackend.routers.source")
router = APIRouter(
    prefix="/source",
    tags=["source"],
)


@router.get("/source_position/", response_model=SourcePositionResponse)
async def source_position(
    source_location: sourceLocationMetaDep,
    group_id: int | None = None,
):
    if source_location.ref_basename is None:
        raise HTTPException(status_code=422, detail="Ref basename is invalid.")
    sky_coord = SkyCoord(source_location.ra, source_location.dec, unit="deg")
    source_response = SourcePositionResponse(
        ref_basename=source_location.ref_basename,
        x=source_location.x,
        y=source_location.y,
        ra=source_location.ra,
        dec=source_location.dec,
        ra_hms=sky_coord.ra.to_string(unit="hourangle", sep=":", precision=3),
        dec_dms=sky_coord.dec.to_string(sep=":", precision=2, alwayssign=True),
        group_id=group_id,
    )
    return source_response.model_dump(exclude_none=True)


@router.get(
    "/dispersion_trace/",
    description="Given (x, y) in the detector frame of the first grism image of the group, \
        return the dispersion trace (dict with 'wavelengths', 'trace_xs', 'trace_ys' as lists) in that grism image.",
    response_model=DispersionTraceResponse,
)
async def dispersion_trace(
    settings: settingDep,
    grism_box: grismBoxDep,
    ref_basename: refBasenameDep,
    group_id: Annotated[
        int | None,
        Query(
            description="The group ID to use the first grism image from. If None, the 'basename' must be provided to identify the grism image."
        ),
    ] = None,
    x: Annotated[
        float | None,
        Query(
            description="The x-coordinate in the detector frame. If None, use the center of the detector."
        ),
    ] = None,
    y: Annotated[
        float | None,
        Query(
            description="The y-coordinate in the detector frame. If None, use the center of the detector."
        ),
    ] = None,
    wavemin: Annotated[
        float | None,
        Query(
            description="The minimum wavelength (in microns) of the trace to compute. If not provided, use 3.8 µm."
        ),
    ] = None,
    wavemax: Annotated[
        float | None,
        Query(
            description="The maximum wavelength (in microns) of the trace to compute. If not provided, use 5.0 µm."
        ),
    ] = None,
):
    if ref_basename is None:
        raise HTTPException(status_code=422, detail="Ref basename is invalid.")
    stage_grism = settings.grism_products_stage
    if wavemin is None:
        wavemin = 3.8
    if wavemax is None:
        wavemax = 5.0
    grism_ref_info = grism_box[ref_basename]
    grism_wcs = grism_ref_info[stage_grism].wcs
    data_shape = grism_ref_info[stage_grism].data.shape
    if x is None:
        x = data_shape[1] / 2
    if y is None:
        y = data_shape[0] / 2
    # Grism detector: x_source, y_source, x_wave, y_wave, order
    # detector: x, y, wavelength, 1
    trans_grism_detector_to_detector = grism_wcs.get_transform(
        "grism_detector", "detector"
    )
    trans_detector_to_grism_detector = grism_wcs.get_transform(
        "detector", "grism_detector"
    )
    x_wave_min, y_wave_min, *_ = trans_detector_to_grism_detector(x, y, wavemin, 1)
    x_wave_max, y_wave_max, *_ = trans_detector_to_grism_detector(x, y, wavemax, 1)
    if grism_ref_info.pupil == "GRISMR":
        endpoint_shorter = min(x_wave_min, x_wave_max)
        endpoint_longer = max(x_wave_min, x_wave_max)
    else:
        endpoint_shorter = min(y_wave_min, y_wave_max)
        endpoint_longer = max(y_wave_min, y_wave_max)
    pixel_waves = np.arange(
        np.ceil(endpoint_shorter), np.floor(endpoint_longer) + 1, 1
    ).astype("int")
    if grism_ref_info.pupil == "GRISMR":
        _, _, wavelengths, _ = trans_grism_detector_to_detector(pixel_waves, y, x, y, 1)
        trace_xs, trace_ys, *_ = trans_detector_to_grism_detector(x, y, wavelengths, 1)
    else:
        _, _, wavelengths, _ = trans_grism_detector_to_detector(x, pixel_waves, x, y, 1)
        trace_xs, trace_ys, *_ = trans_detector_to_grism_detector(x, y, wavelengths, 1)

    return {
        "group_id": group_id,
        "ref_basename": ref_basename,
        "input_x": x,
        "input_y": y,
        "wavelengths": np.round(wavelengths, 6).tolist(),
        "trace_xs": trace_xs.astype(np.int32).tolist(),
        "trace_ys": trace_ys.astype(np.int32).tolist(),
        "mean_pixel_scale": -(np.mean(np.diff(wavelengths))),
    }


@router.get(
    "/extract_spectrum/",
    description="Response includes 'covered' (bool), 'wavelength' (list of float), 'spectrum_2d' (2D list of float), \
        and 'error_2d' (2D list of float). If 'covered' is False, the other fields will be empty lists.",
    response_model=ExtractedSpectrumResponse,
)
def extract_spectrum(
    source_location: sourceLocationMetaDep,
    wavelength_min: Annotated[
        float,
        Query(
            description="The minimum wavelength (in microns) of the extracted spectrum."
        ),
    ],
    wavelength_max: Annotated[
        float,
        Query(
            description="The maximum wavelength (in microns) of the extracted spectrum."
        ),
    ],
    settings: settingDep,
    grism_box: grismBoxDep,
    aperture_size: Annotated[
        int, Query(description="The aperture size to use for spectrum extraction.")
    ],
    extract_mode: Annotated[
        Literal["GRISMR", "GRISMC"],
        Query(description="The grism mode of the extracted spectrum."),
    ] = "GRISMR",
):
    ra, dec = source_location.ra, source_location.dec
    if ra is None or dec is None:
        raise HTTPException(
            status_code=422,
            detail="Cannot derive RA and Dec from the source location.",
        )
    grism_stage = settings.grism_products_stage
    extracted_results = grism_box.extract(
        ra=ra,
        dec=dec,
        wave_end_short=wavelength_min,
        wave_end_long=wavelength_max,
        stage_with_wcs=grism_stage,
        aperture_size=aperture_size,
        extract_mode=extract_mode,
    )
    if len(extracted_results) == 0:
        return {
            "covered": False,
            "wavelength": [],
            "spectrum_2d": [],
            "error_2d": [],
        }
    combined_result = grism_box.resample_and_combine(
        extracted_results, grid_strategy="median", combine_method="mean"
    )
    response = {
        "covered": True,
    }
    for key, value in combined_result.items():
        response[key] = np.nan_to_num(value, nan=0.0).tolist()
    return response


@router.get(
    "/ned_search/",
    description="Search for a source in the NED database.",
)
def ned_search(
    ra: Annotated[float, Query(description="The right ascension of the source.")],
    dec: Annotated[float, Query(description="The declination of the source.")],
    radius: Annotated[
        float, Query(description="The radius of the search region (arcsec).")
    ],
):
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore")
        coord = SkyCoord(ra, dec, unit=(u.deg, u.deg))
        try:
            result_table = Ned.query_region(coord, radius=radius * u.arcsec)
        except Exception as e:
            logger.exception(f"NED query failed: {str(e)}")
            raise HTTPException(status_code=500, detail=f"NED query failed: {str(e)}")

    response = []
    if result_table is not None:
        for row in result_table:
            encoded_name = urllib.parse.quote(row["Object Name"])

            redshift = row["Redshift"]
            if (
                redshift is None
                or (np.isscalar(redshift) and np.isnan(redshift))
                or np.ma.is_masked(redshift)
            ):
                redshift = None

            response.append(
                {
                    "object_name": str(row["Object Name"]),
                    "ra": float(row["RA"]),
                    "dec": float(row["DEC"]),
                    "redshift": redshift,
                    "url": f"https://ned.ipac.caltech.edu/byname?objname={encoded_name}",
                }
            )
    return response
