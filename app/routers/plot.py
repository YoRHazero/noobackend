from fastapi import APIRouter, HTTPException, Response
import logging

from app.dependencies import catalogSessionDep, settingDep
from app.models.catalog import SourceCatalog, FitResult
from app.schemas import (
    FitPlotRequest,
)


logger = logging.getLogger("noobackend.routers.plot")
router = APIRouter(
    prefix="/plot",
    tags=["plot"],
)


@router.get("/fit/{job_id}/{model_name}")
async def get_fit_plot(
    job_id: str,
    model_name: str,
    catalog_session: catalogSessionDep,
    settings: settingDep,
):
    """
    On-demand generation of fit plot (GET request for <img> tags).
    """
    return await _generate_plot(
        job_id=job_id,
        model_name=model_name,
        catalog_session=catalog_session,
        settings=settings,
        plot_type="fit",
    )


@router.get("/posterior/{job_id}/{model_name}")
async def get_posterior_plot(
    job_id: str,
    model_name: str,
    catalog_session: catalogSessionDep,
    settings: settingDep,
):
    """
    On-demand generation of posterior plot.
    """
    return await _generate_plot(
        job_id=job_id,
        model_name=model_name,
        catalog_session=catalog_session,
        settings=settings,
        plot_type="posterior",
    )


@router.post("/fit/")
async def generate_fit_plot_post(
    request: FitPlotRequest,
    catalog_session: catalogSessionDep,
    settings: settingDep,
):
    """
    Custom fit plot generation with configuration (POST).
    """
    # Resolve job_id
    job_id = request.job_id
    if not job_id and request.source_id:
        # Fallback to latest job for source
        source = catalog_session.get(SourceCatalog, request.source_id)
        if not source or not source.fit_results:
            raise HTTPException(
                status_code=404, detail="Source or fit results not found."
            )
        runs = sorted(source.fit_results, key=lambda x: x.created_at, reverse=True)
        job_id = runs[0].job_id

    if not job_id:
        raise HTTPException(
            status_code=400, detail="Either job_id or source_id must be provided."
        )

    return await _generate_plot(
        job_id=job_id,
        model_name=request.model_name,
        catalog_session=catalog_session,
        settings=settings,
        plot_type="fit",
        config=request.config,
    )


async def _generate_plot(
    job_id: str,
    model_name: str,
    catalog_session: catalogSessionDep,
    settings: settingDep,
    plot_type: str = "fit",
    config: object = None,
):
    # Retrieve FitResult using job_id (it's unique in FitResult table)
    # Using SQLModel select
    from sqlmodel import select

    statement = select(FitResult).where(FitResult.job_id == job_id)
    results = catalog_session.exec(statement).all()
    if not results:
        raise HTTPException(
            status_code=404, detail=f"FitResult for job {job_id} not found."
        )
    fit_result = results[0]

    # Check if request_json is available for re-extraction
    if not fit_result.request_json:
        raise HTTPException(
            status_code=400,
            detail=f"Fit result for job {job_id} is missing request parameters.",
        )

    # Parse fit request
    try:
        from app.schemas import FitBodyRequest

        fit_body = FitBodyRequest.model_validate(fit_result.request_json)
    except Exception as e:
        logger.exception(f"Failed to parse request JSON for job {job_id}: {e}")
        raise HTTPException(status_code=500, detail=f"Failed to parse fit request: {e}")

    # Find ModelResult
    model_result = next(
        (m for m in fit_result.model_results if m.model_label == model_name), None
    )
    if not model_result:
        raise HTTPException(
            status_code=404,
            detail=f"Model {model_name} not found in job {job_id}.",
        )

    # Get FitConfig
    fit_config = next((m for m in fit_body.fit if m.model_name == model_name), None)
    if fit_config is None:
        raise HTTPException(status_code=404, detail="Model config not found.")

    # Extract spectrum
    from app.services import spectrum

    try:
        spectrum_data = spectrum.extract_spectrum(
            extraction_request=fit_body.extraction,
            fit_config=fit_config,
            settings=settings,
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Spectrum extraction failed: {e}")

    if spectrum_data is None:
        raise HTTPException(status_code=404, detail="No spectrum data found.")

    wave = spectrum_data["wavelength"]
    flux = spectrum_data["flux_1d"]
    err = spectrum_data["error_1d"]
    spectrum_2d = spectrum_data.get("spectrum_2d")

    # Load trace
    if not model_result.trace_file:
        raise HTTPException(status_code=404, detail="Trace file not recorded.")

    trace_path = settings.ASSETS_FITTING_TRACE_DIR / job_id / model_result.trace_file

    import arviz as az

    try:
        if trace_path.exists():
            trace = az.from_netcdf(str(trace_path))
        else:
            trace = None  # Some plots might work without trace? Fit plot usually needs it for uncertainty
            if plot_type == "posterior":
                raise HTTPException(
                    status_code=404, detail="Trace file missing for posterior plot."
                )
    except Exception as e:
        logger.warning(f"Failed to load trace: {e}")
        trace = None

    # Reconstruct fitted models
    from app.schemas.fit_models import FitGaussianModel, FitLinearModel

    reconstructed_models = []
    for comp in model_result.components:
        try:
            if comp.component_type == "gaussian":
                m = FitGaussianModel.model_validate(comp.parameters_json)
            elif comp.component_type == "linear":
                m = FitLinearModel.model_validate(comp.parameters_json)
            else:
                continue
            reconstructed_models.append(m)
        except Exception:
            pass

    # Generate Plot
    from app.services.plotting import generate_custom_fit_plot, generate_posterior_plot

    try:
        if plot_type == "fit":
            waic_info = {"waic": model_result.waic, "waic_se": model_result.waic_se}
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
        elif plot_type == "posterior":
            if trace is None:
                raise HTTPException(
                    status_code=400, detail="Trace required for posterior plot"
                )
            buf = generate_posterior_plot(
                trace=trace,
                fit_config=fit_config,
                save_path=None,  # Return buffer
            )
        else:
            raise HTTPException(status_code=400, detail="Unknown plot type")

        return Response(content=buf.getvalue(), media_type="image/png")
    except Exception as e:
        logger.exception(f"Plot generation failed: {e}")
        raise HTTPException(status_code=500, detail=f"Plot generation failed: {e}")
