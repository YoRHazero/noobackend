from typing import Annotated
from fastapi import APIRouter, Request, HTTPException, Body, Query, Response
from pydantic import BaseModel
from app.schemas import (
    FitJobStatusResponse,
    JobStatus,
    FitResultPayload,
    PaginatedCatalogResponse,
    CatalogItemResponse,
    FitBodyRequest,
    PlotConfiguration,
)
from sqlmodel import select, func, desc
from sqlalchemy.orm import selectinload
from concurrent.futures import ProcessPoolExecutor
import shutil

from app.dependencies import fitBodyDep, cacheSessionDep, catalogSessionDep, settingDep
from app.models.fitjob import FitJob
from app.models.catalog import SourceCatalog, SpectralFitResult
from app.services.linefit import run_fit_job
import logging

logger = logging.getLogger("noobackend.routers.fit")
router = APIRouter(
    prefix="/fit",
    tags=["fit"],
)


@router.post("/submit/", response_model=FitJobStatusResponse)
async def submit_fit_job(
    request: Request,
    fit_body: fitBodyDep,
    settings: settingDep,
    cache_session: cacheSessionDep,
):
    job_id = fit_body.extraction.source_meta.source_id

    # Check for existing job
    existing_job = cache_session.get(FitJob, job_id)
    if existing_job:
        if existing_job.status in [JobStatus.pending, JobStatus.processing]:
            # If job is already running or pending, return current status
            return FitJobStatusResponse(
                job_id=job_id,
                status=existing_job.status,
                result=FitResultPayload.model_validate_json(existing_job.result_json)
                if existing_job.result_json
                else None,
                error=existing_job.error_msg,
            )
        else:
            # If job is completed or failed, we re-run it.
            # Update existing record to pending
            existing_job.status = JobStatus.pending
            existing_job.request_json = fit_body.model_dump_json()
            existing_job.meta_json = fit_body.extraction.source_meta.model_dump_json()
            existing_job.result_json = None  # Clear previous results
            existing_job.error_msg = None  # Clear previous errors

            job_record = existing_job
            cache_session.add(job_record)
    else:
        # Create new job
        job_record = FitJob(
            id=job_id,
            status=JobStatus.pending,
            request_json=fit_body.model_dump_json(),
            meta_json=fit_body.extraction.source_meta.model_dump_json(),
        )
        cache_session.add(job_record)

    cache_session.commit()
    cache_session.refresh(job_record)

    pool: ProcessPoolExecutor = request.app.state.process_pool
    if pool is None:
        raise HTTPException(status_code=500, detail="Process pool is not initialized.")
    try:
        pool.submit(
            run_fit_job,
            job_id=job_id,
            request_json=fit_body.model_dump_json(),
            settings=settings,
        )
    except Exception as e:
        logger.exception(f"Failed to submit fit job {job_id} to process pool: {e}")

    return FitJobStatusResponse(
        job_id=job_id, status=job_record.status, result=None, error=None
    )


@router.get("/status/{job_id}/", response_model=FitJobStatusResponse)
async def get_fit_job_status(
    job_id: str,
    cache_session: cacheSessionDep,
):
    try:
        job_record = cache_session.get(FitJob, job_id)
    except Exception as e:
        logger.exception(f"Failed to retrieve fit job {job_id} from cache: {e}")

    if job_record is None:
        raise HTTPException(
            status_code=404, detail=f"Fit job with ID {job_id} not found."
        )

    result = None
    error = None
    if job_record.status == JobStatus.completed and job_record.result_json is not None:
        result = job_record.result_json
        result_payload = FitResultPayload.model_validate_json(result)
    else:
        result_payload = None

    if job_record.status == JobStatus.failed and job_record.error_msg is not None:
        error = job_record.error_msg

    return FitJobStatusResponse(
        job_id=job_id, status=job_record.status, result=result_payload, error=error
    )


@router.post("/save/{source_id}/")
async def save_fit_result(
    source_id: str,
    settings: settingDep,
    cache_session: cacheSessionDep,
    catalog_session: catalogSessionDep,
    tags: Annotated[list[str], Body(default_factory=list, embed=True)],
    user: Annotated[str | None, Body(embed=True)] = None,
):
    """
    Save fitting results from temporary storage to permanent assets directory
    and transfer data from cache.db to catalog.db.

    Args:
        source_id: The unique identifier for the source/fitting job
        settings: Application settings containing directory paths
        cache_session: Database session for cache.db
        catalog_session: Database session for catalog.db

    Returns:
        A success message with details about the saved results
    """
    # 1. Retrieve fit job from cache.db
    job_record = cache_session.get(FitJob, source_id)
    if job_record is None:
        raise HTTPException(
            status_code=404, detail=f"Fit job with ID {source_id} not found in cache."
        )

    # 2. Check if job is completed
    if job_record.status != JobStatus.completed:
        raise HTTPException(
            status_code=400,
            detail=f"Fit job {source_id} is not completed (status: {job_record.status}).",
        )

    # 3. Parse result payload
    if job_record.result_json is None:
        raise HTTPException(
            status_code=400, detail=f"Fit job {source_id} has no results to save."
        )

    try:
        result_payload = FitResultPayload.model_validate_json(job_record.result_json)
    except Exception as e:
        logger.exception(f"Failed to parse result JSON for job {source_id}: {e}")
        raise HTTPException(status_code=500, detail=f"Failed to parse fit results: {e}")

    # 4. Copy files from temp to assets
    temp_plots_dir = settings.TEMP_FITTING_PLOT_DIR / source_id
    temp_traces_dir = settings.TEMP_FITTING_TRACE_DIR / source_id
    assets_plots_dir = settings.ASSETS_FITTING_PLOT_DIR / source_id
    assets_traces_dir = settings.ASSETS_FITTING_TRACE_DIR / source_id

    # Create assets directories if they don't exist
    assets_plots_dir.mkdir(parents=True, exist_ok=True)
    assets_traces_dir.mkdir(parents=True, exist_ok=True)

    # Copy plot files
    if temp_plots_dir.exists():
        for plot_file in temp_plots_dir.iterdir():
            if plot_file.is_file():
                dest_file = assets_plots_dir / plot_file.name
                shutil.copy2(plot_file, dest_file)
                logger.info(f"Copied plot file: {plot_file.name} to assets")
    else:
        logger.warning(f"Temp plots directory not found: {temp_plots_dir}")

    # Copy trace files
    if temp_traces_dir.exists():
        for trace_file in temp_traces_dir.iterdir():
            if trace_file.is_file():
                dest_file = assets_traces_dir / trace_file.name
                shutil.copy2(trace_file, dest_file)
                logger.info(f"Copied trace file: {trace_file.name} to assets")
    else:
        logger.warning(f"Temp traces directory not found: {temp_traces_dir}")

    # 5. Parse metadata from job
    if job_record.meta_json is None:
        raise HTTPException(
            status_code=400, detail=f"Fit job {source_id} has no metadata."
        )

    try:
        from app.schemas import SourceMetaBodyRequest

        source_meta = SourceMetaBodyRequest.model_validate_json(job_record.meta_json)
    except Exception as e:
        logger.exception(f"Failed to parse metadata JSON for job {source_id}: {e}")
        raise HTTPException(
            status_code=500, detail=f"Failed to parse source metadata: {e}"
        )

    # 6. Create or update SourceCatalog entry
    source_catalog = catalog_session.get(SourceCatalog, source_id)

    if source_catalog is None:
        # Create new source catalog entry
        source_catalog = SourceCatalog(
            id=source_id,
            ra=source_meta.ra,
            dec=source_meta.dec,
            ref_basename=source_meta.ref_basename,
            pixel_x=int(source_meta.x) if source_meta.x is not None else 0,
            pixel_y=int(source_meta.y) if source_meta.y is not None else 0,
            tags=tags,
            z=source_meta.z,
            user=user,
        )
        catalog_session.add(source_catalog)
        catalog_session.flush()  # Ensure source_catalog.id is available
        logger.info(f"Created new source catalog entry for {source_id}")
    else:
        logger.info(f"Source catalog entry already exists for {source_id}")

    # 7. Build dictionaries for SpectralFitResult
    trace_filename_dict = {}
    plot_url_dict = {}
    posterior_url_dict = {}

    for model_name, result in result_payload.results.items():
        trace_filename_dict[model_name] = result.trace_filename
        # Update URLs to point to assets instead of temp
        plot_url_dict[model_name] = result.plot_file_url.replace("/temp/", "/assets/")
        posterior_url_dict[model_name] = result.plot_posterior_url.replace(
            "/temp/", "/assets/"
        )

    # Calculate delta WAIC (difference between best and second best)
    waic_values = [(name, res.waic) for name, res in result_payload.results.items()]
    waic_values.sort(
        key=lambda x: x[1], reverse=True
    )  # Sort by WAIC descending (higher is better)

    if len(waic_values) >= 2:
        delta_waic = waic_values[0][1] - waic_values[1][1]
        # Get the WAIC SE of the best model
        best_result = result_payload.results[waic_values[0][0]]
        delta_waic_se = best_result.waic_se
    elif len(waic_values) == 1:
        best_result = result_payload.results[waic_values[0][0]]
        delta_waic = best_result.waic
        delta_waic_se = best_result.waic_se
    else:
        delta_waic = None
        delta_waic_se = None

    # Update model comparison plot URL
    model_comparison_url = result_payload.model_comparison_plot_url
    if model_comparison_url:
        model_comparison_url = model_comparison_url.replace("/temp/", "/assets/")

    # 8. Create SpectralFitResult entry
    spectral_fit_result = SpectralFitResult(
        source_id=source_id,
        delta_waic=delta_waic,
        delta_waic_se=delta_waic_se,
        best_model_name=result_payload.best_model_name,
        trace_filename_dict=trace_filename_dict,
        plot_url_dict=plot_url_dict,
        posterior_url_dict=posterior_url_dict,
        model_comparison_plot_url=model_comparison_url or "",
        full_results_json=job_record.result_json,
        fit_request_json=job_record.request_json,
    )

    catalog_session.add(spectral_fit_result)
    catalog_session.commit()

    logger.info(f"Successfully saved fit results for {source_id} to catalog.db")

    return {
        "status": "success",
        "source_id": source_id,
        "message": "Fit results saved to assets and catalog.db",
        "files_copied": {
            "plots_dir": str(assets_plots_dir),
            "traces_dir": str(assets_traces_dir),
        },
        "catalog_entry_id": spectral_fit_result.id,
    }


@router.get("/catalog/", response_model=PaginatedCatalogResponse)
async def list_catalog(
    catalog_session: catalogSessionDep,
    page: Annotated[int, Query(ge=1)] = 1,
    page_size: Annotated[int, Query(ge=1, le=100)] = 20,
    sort_desc: Annotated[bool, Query()] = True,
):
    statement = select(SourceCatalog).options(
        selectinload(SourceCatalog.spectral_fit_results)
    )

    if sort_desc:
        statement = statement.order_by(desc(SourceCatalog.created_at))
    else:
        statement = statement.order_by(SourceCatalog.created_at)

    total = catalog_session.exec(select(func.count()).select_from(SourceCatalog)).one()

    offset = (page - 1) * page_size
    results = catalog_session.exec(statement.offset(offset).limit(page_size)).all()

    response_items = []
    for source in results:
        item_data = source.model_dump()

        extra_fields = {
            "best_model_name": None,
            "plot_url_dict": None,
            "posterior_url_dict": None,
            "model_comparison_plot_url": None,
            "best_model_plot_url": None,
            "best_model_posterior_url": None,
        }

        if source.spectral_fit_results:
            fit_res = source.spectral_fit_results[0]

            best_model = fit_res.best_model_name
            extra_fields["best_model_name"] = best_model
            extra_fields["plot_url_dict"] = (
                fit_res.plot_url_dict if fit_res.plot_url_dict else None
            )
            extra_fields["posterior_url_dict"] = (
                fit_res.posterior_url_dict if fit_res.posterior_url_dict else None
            )
            extra_fields["model_comparison_plot_url"] = (
                fit_res.model_comparison_plot_url
            )

            if fit_res.plot_url_dict:
                extra_fields["best_model_plot_url"] = fit_res.plot_url_dict.get(
                    best_model
                )
            if fit_res.posterior_url_dict:
                extra_fields["best_model_posterior_url"] = (
                    fit_res.posterior_url_dict.get(best_model)
                )

        response_items.append(CatalogItemResponse(**item_data, **extra_fields))

    return PaginatedCatalogResponse(
        total=total, page=page, page_size=page_size, items=response_items
    )


@router.delete("/catalog/{source_id}/")
async def delete_catalog_entry(
    source_id: str,
    catalog_session: catalogSessionDep,
    settings: settingDep,
):
    source = catalog_session.get(SourceCatalog, source_id)
    if not source:
        raise HTTPException(
            status_code=404, detail=f"Source catalog entry {source_id} not found."
        )

    # Delete asset files
    assets_plots_dir = settings.ASSETS_FITTING_PLOT_DIR / source_id
    assets_traces_dir = settings.ASSETS_FITTING_TRACE_DIR / source_id

    if assets_plots_dir.exists():
        shutil.rmtree(assets_plots_dir)
        logger.info(f"Deleted assets plots directory for {source_id}")

    if assets_traces_dir.exists():
        shutil.rmtree(assets_traces_dir)
        logger.info(f"Deleted assets traces directory for {source_id}")

    # Delete from database
    catalog_session.delete(source)
    catalog_session.commit()

    logger.info(f"Deleted source catalog entry {source_id}")

    return {
        "status": "success",
        "message": f"Deleted source {source_id} and associated assets.",
    }


class FitPlotRequest(BaseModel):
    source_id: str
    model_name: str
    config: PlotConfiguration | None = None


@router.post("/plot/")
async def generate_fit_plot(
    request: FitPlotRequest,
    catalog_session: catalogSessionDep,
    settings: settingDep,
):
    source_id = request.source_id
    model_name = request.model_name
    config = request.config

    # 1. Retrieve source catalog and spectral fit result
    source = catalog_session.get(SourceCatalog, source_id)
    if not source:
        raise HTTPException(
            status_code=404, detail=f"Source {source_id} not found in catalog."
        )

    if not source.spectral_fit_results:
        raise HTTPException(
            status_code=404,
            detail=f"No spectral fit results found for source {source_id}.",
        )

    # Assuming we take the latest result or the only one
    # If there are multiple, we might need a way to specify, but for now take the first
    fit_result = source.spectral_fit_results[0]

    # 2. Parse request and result
    try:
        fit_body = FitBodyRequest.model_validate_json(fit_result.fit_request_json)
    except Exception as e:
        logger.exception(f"Failed to parse request JSON for source {source_id}: {e}")
        raise HTTPException(status_code=500, detail=f"Failed to parse fit request: {e}")

    try:
        result_payload = FitResultPayload.model_validate_json(
            fit_result.full_results_json
        )
    except Exception as e:
        logger.exception(f"Failed to parse result JSON for source {source_id}: {e}")
        raise HTTPException(status_code=500, detail=f"Failed to parse fit result: {e}")

    # 3. Get fit configuration for the specific model
    fit_config = next((m for m in fit_body.fit if m.model_name == model_name), None)
    if fit_config is None:
        raise HTTPException(
            status_code=404,
            detail=f"Model {model_name} not found in fit configuration for source {source_id}.",
        )

    # 5. Extract spectrum (wave, flux, err)
    from app.services import spectrum

    try:
        spectrum_data = spectrum.extract_spectrum(
            extraction_request=fit_body.extraction,
            fit_config=fit_config,
            settings=settings,
        )
    except Exception as e:
        logger.exception(f"Failed to extract spectrum for job {source_id}: {e}")
        raise HTTPException(status_code=500, detail=f"Failed to extract spectrum: {e}")

    if spectrum_data is None:
        raise HTTPException(
            status_code=404,
            detail=f"No spectrum data found for job {source_id}.",
        )

    wave = spectrum_data["wavelength"]
    flux = spectrum_data["flux_1d"]
    err = spectrum_data["error_1d"]
    spectrum_2d = spectrum_data.get("spectrum_2d")

    # 6. Retrieve fitted models and waic info
    if model_name not in result_payload.results:
        raise HTTPException(
            status_code=404,
            detail=f"Model {model_name} not found in fit results for job {source_id}.",
        )

    single_result = result_payload.results[model_name]
    fitted_models = single_result.fitted_models
    waic_info = {"waic": single_result.waic, "waic_se": single_result.waic_se}

    # 7. Load trace (check assets first since catalog items are saved)
    trace_path = (
        settings.ASSETS_FITTING_TRACE_DIR / source_id / single_result.trace_filename
    )
    if not trace_path.exists():
        # Try temp dir as fallback (for unsaved jobs)
        trace_path = (
            settings.TEMP_FITTING_TRACE_DIR / source_id / single_result.trace_filename
        )

    if not trace_path.exists():
        raise HTTPException(
            status_code=404,
            detail=f"Trace file not found for job {source_id}, model {model_name}.",
        )

    try:
        import arviz as az

        trace = az.from_netcdf(str(trace_path))
    except Exception as e:
        logger.warning(f"Failed to load trace for job {source_id}: {e}")
        trace = None

    # 8. Generate plot
    from app.services.plotting import generate_custom_fit_plot

    try:
        buf = generate_custom_fit_plot(
            wave=wave,
            flux=flux,
            err=err,
            spectrum_2d=spectrum_2d,
            fitted_models=fitted_models,
            waic_info=waic_info,
            trace=trace,
            config=config,
            model_name=model_name,
        )
        return Response(content=buf.getvalue(), media_type="image/png")
    except Exception as e:
        logger.exception(f"Failed to generate plot for job {source_id}: {e}")
        raise HTTPException(status_code=500, detail=f"Failed to generate plot: {e}")
