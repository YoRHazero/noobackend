from functools import lru_cache
from pathlib import Path
import numpy as np
import logging

from jwstnoobfriend.navigation import FileBox
from app.config import EnvironmentSettings
from app.schemas.fit import ExtractionConfigBodyRequest, FitConfiguration

logger = logging.getLogger("noobackend.services.spectrum")


@lru_cache(maxsize=1)
def _load_box(box_path: Path) -> FileBox:
    return FileBox.load(filepath=box_path)


def extract_spectrum(
    extraction_request: ExtractionConfigBodyRequest,
    fit_configs: list[FitConfiguration],
    settings: EnvironmentSettings,
) -> dict[str, np.ndarray] | None:
    """
    Extract 1D spectrum from GrismBox based on extraction request.
    Returns a dictionary with 'wavelength', 'flux_1d', 'error_1d', 'spectrum_2d',
    and 'error_2d' or None if failed.
    """
    grism_box = _load_box(settings.grism_box_path)
    extraction_config = extraction_request.extraction_config

    if extraction_config.wavelength_range is None:
        range_min = []
        range_max = []
        for fit_config in fit_configs:
            range_min.extend(
                [model.range.min for model in fit_config.models if model.active]
            )
            range_max.extend(
                [model.range.max for model in fit_config.models if model.active]
            )

        if not range_min or not range_max:
            msg = "No active models or wavelength ranges found."
            logger.exception(msg)
            raise ValueError(msg)
        else:
            wavemin = max(range_min)
            wavemax = min(range_max)
    else:
        wavemin = extraction_config.wavelength_range.min
        wavemax = extraction_config.wavelength_range.max

    extracted_result = grism_box.extract(
        ra=extraction_request.source_meta.ra,
        dec=extraction_request.source_meta.dec,
        stage_with_wcs=settings.grism_products_stage,
        aperture_size=extraction_config.aperture_size,
        wave_end_short=wavemin,
        wave_end_long=wavemax,
        extract_mode=extraction_config.extract_mode,
        valid_threshold_length=10,
    )
    if len(extracted_result) == 0:
        msg = "No extracted spectrum found for the given source and wavelength range."
        logger.exception(msg)
        raise ValueError(msg)
    combined_spectrum = grism_box.resample_and_combine(
        extracted_result, grid_strategy="median", combine_method="mean"
    )
    wave = combined_spectrum["wavelength"]
    flux_2d = combined_spectrum["spectrum_2d"]
    error_2d = combined_spectrum["error_2d"]

    flux_1d = np.nansum(flux_2d, axis=0)
    error_1d = np.sqrt(np.nansum(error_2d**2, axis=0))

    # Calculate median error from valid (positive) errors only
    positive_errors = error_1d[error_1d > 0]
    if len(positive_errors) > 0:
        median_error = np.nanmedian(positive_errors)
        # Filter out points with error < 10% of median (likely artifacts)
        valid_mask = (~np.isnan(flux_1d)) & (error_1d > 0.1 * median_error)
    else:
        # Fallback if no positive errors found
        valid_mask = (~np.isnan(flux_1d)) & (error_1d > 0)

    return {
        "wavelength": wave[valid_mask],
        "flux_1d": flux_1d[valid_mask],
        "error_1d": error_1d[valid_mask],
        "spectrum_2d": flux_2d[:, valid_mask],
        "error_2d": error_2d[:, valid_mask],
    }
