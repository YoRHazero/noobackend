from fastapi import APIRouter, HTTPException, Response
import logging

from app.dependencies import catalogSessionDep, settingDep
from app.models.catalog import SourceCatalog, FitResult, ModelResult
from app.schemas import (
    FitResultPayload,
    FitBodyRequest,
    FitPlotRequest,
)


logger = logging.getLogger("noobackend.routers.plot")
router = APIRouter(
    prefix="/plot",
    tags=["plot"],
)


@router.post("/fit/")
async def generate_fit_plot(
    request: FitPlotRequest,
    catalog_session: catalogSessionDep,
    settings: settingDep,
):
    source_id = request.source_id
    model_name = request.model_name
    config = request.config

    # 1. Retrieve source catalog
    source = catalog_session.get(SourceCatalog, source_id)
    if not source:
        raise HTTPException(
            status_code=404, detail=f"Source {source_id} not found in catalog."
        )

    if not source.fit_results:
        raise HTTPException(
            status_code=404,
            detail=f"No fit results found for source {source_id}.",
        )

    # 2. Get the specific FitResult (Run)
    # Strategy: Find the latest run (based on created_at)
    # In future we might let user specify job_id in request
    runs = sorted(source.fit_results, key=lambda x: x.created_at, reverse=True)
    fit_result = runs[0]
    job_id = fit_result.job_id

    # Check if request_json is available for re-extraction
    if not fit_result.request_json:
        raise HTTPException(
            status_code=400,
            detail=f"Fit result {fit_result.id} is missing request parameters needed for plotting.",
        )

    # 3. Parse fit request to get Config and Extraction Params
    try:
        fit_body = FitBodyRequest.model_validate(fit_result.request_json)
    except Exception as e:
        logger.exception(f"Failed to parse request JSON for job {job_id}: {e}")
        raise HTTPException(status_code=500, detail=f"Failed to parse fit request: {e}")

    # 4. Find the specific ModelResult
    model_result = next(
        (m for m in fit_result.model_results if m.model_label == model_name), None
    )
    if not model_result:
        raise HTTPException(
            status_code=404,
            detail=f"Model {model_name} not found in fit result {fit_result.id}.",
        )

    # 5. Get FitConfig for this model
    fit_config = next((m for m in fit_body.fit if m.model_name == model_name), None)
    if fit_config is None:
        raise HTTPException(
            status_code=404,
            detail=f"Configuration for model {model_name} not found in fit request.",
        )

    # 6. Extract spectrum (wave, flux, err)
    from app.services import spectrum

    try:
        spectrum_data = spectrum.extract_spectrum(
            extraction_request=fit_body.extraction,
            fit_config=fit_config,
            settings=settings,
        )
    except Exception as e:
        logger.exception(f"Failed to extract spectrum for job {job_id}: {e}")
        raise HTTPException(status_code=500, detail=f"Failed to extract spectrum: {e}")

    if spectrum_data is None:
        raise HTTPException(
            status_code=404,
            detail=f"No spectrum data found for job {job_id}.",
        )

    wave = spectrum_data["wavelength"]
    flux = spectrum_data["flux_1d"]
    err = spectrum_data["error_1d"]
    spectrum_2d = spectrum_data.get("spectrum_2d")

    # 7. Load trace (from assets, using relative path stored in ModelResult)
    # trace_file is e.g. "trace_uuid.nc"
    if not model_result.trace_file:
        raise HTTPException(
            status_code=404,
            detail=f"No trace file recorded for model {model_name}.",
        )

    trace_path = settings.ASSETS_FITTING_TRACE_DIR / job_id / model_result.trace_file

    if not trace_path.exists():
        # Fallback to temp? No, catalog implies assets.
        raise HTTPException(
            status_code=404,
            detail=f"Trace file not found at {trace_path}.",
        )

    try:
        import arviz as az

        trace = az.from_netcdf(str(trace_path))
    except Exception as e:
        logger.warning(f"Failed to load trace for job {job_id}: {e}")
        trace = None

    # 8. Reconstruct fitted_models and waic_info from database or recalculate?
    # generate_custom_fit_plot takes `fitted_models` (list of FitModel objects) and `waic_info`.
    # `waic_info` is easy:
    waic_info = {"waic": model_result.waic, "waic_se": model_result.waic_se}

    # `fitted_models`: We need to reconstruct the Pydantic objects from `ModelComponent`.
    # ModelComponent has `parameters_json`.
    # fit_config.models contains the configuration (priors etc), but not the *result* values if we modified them?
    # Actually `fitted_models` in `FitResultPayload` contained the *initial* config + fitted values?
    # Usually `FitModel` is the input config. The trace contains the posterior.
    # The plotting function uses `fitted_models` to draw the components (usually by taking the best fit params from trace? or from the object?)
    # Let's check `plotting.py` if possible. But assuming we need to reconstruct the objects.
    # We can use `ModelComponent.parameters_json` to reconstruct the classes.

    from app.schemas.fit_models import FitModel, FitGaussianModel, FitLinearModel

    reconstructed_models = []
    for comp in model_result.components:
        # comp.parameters_json is the dict dump
        # We need to determine which class to use.
        # comp.component_type might help, or the json "kind" field.
        try:
            # Polymorphic loading
            if comp.component_type == "gaussian":
                m = FitGaussianModel.model_validate(comp.parameters_json)
            elif comp.component_type == "linear":
                m = FitLinearModel.model_validate(comp.parameters_json)
            else:
                # Generic fallback or skip
                logger.warning(f"Unknown component type {comp.component_type}")
                continue
            reconstructed_models.append(m)
        except Exception as e:
            logger.warning(
                f"Failed to reconstruct model component {comp.component_label}: {e}"
            )

    # 9. Generate plot
    from app.services.plotting import generate_custom_fit_plot

    try:
        buf = generate_custom_fit_plot(
            wave=wave,
            flux=flux,
            err=err,
            spectrum_2d=spectrum_2d,
            fitted_models=reconstructed_models,
            waic_info=waic_info,
            trace=trace,
            config=config,
            model_name=model_name,
        )
        return Response(content=buf.getvalue(), media_type="image/png")
    except Exception as e:
        logger.exception(f"Failed to generate plot for job {job_id}: {e}")
        raise HTTPException(status_code=500, detail=f"Failed to generate plot: {e}")
