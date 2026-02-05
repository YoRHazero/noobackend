from typing import Annotated
from fastapi import APIRouter, HTTPException, Body, Query
from sqlmodel import select, func, desc
from sqlalchemy.orm import selectinload
import shutil
import logging

from app.dependencies import cacheSessionDep, catalogSessionDep, settingDep
from app.models.fitjob import FitJob, JobStatus
from app.models.catalog import SourceCatalog, FitResult, ModelResult, ModelComponent
from app.schemas.catalog import (
    PaginatedCatalogResponse,
    CatalogItemResponse,
    FitResultSummary,
)
from app.schemas.fit import FitResultPayload, SourceMetaBodyRequest

logger = logging.getLogger("noobackend.routers.catalog")
router = APIRouter(
    prefix="/catalog",
    tags=["catalog"],
)


@router.post("/save/{job_id}/")
async def save_fit_result(
    job_id: str,
    settings: settingDep,
    cache_session: cacheSessionDep,
    catalog_session: catalogSessionDep,
    tags: Annotated[list[str], Body(default_factory=list, embed=True)],
):
    """
    Save fitting results from temporary storage to permanent assets directory
    and transfer data from cache.db to catalog.db.
    """
    # 1. Retrieve FitJob
    job = cache_session.get(FitJob, job_id)
    if not job:
        raise HTTPException(status_code=404, detail=f"FitJob {job_id} not found.")

    if job.status != JobStatus.completed:
        raise HTTPException(
            status_code=400,
            detail=f"FitJob {job_id} is not completed (status: {job.status}). Only completed jobs can be saved.",
        )

    if not job.result_json:
        raise HTTPException(
            status_code=500,
            detail=f"FitJob {job_id} completed but result_json is missing.",
        )

    # 2. Asset Persistence (Trace Files)
    # Move/Copy trace files from temp to assets
    temp_trace_dir = settings.TEMP_FITTING_TRACE_DIR / job_id
    assets_trace_dir = settings.ASSETS_FITTING_TRACE_DIR / job_id
    assets_trace_dir.mkdir(parents=True, exist_ok=True)

    if temp_trace_dir.exists():
        # Copy all files from temp to assets
        for item in temp_trace_dir.iterdir():
            if item.is_file():
                shutil.copy2(item, assets_trace_dir / item.name)
    else:
        logger.warning(
            f"Temp trace directory {temp_trace_dir} does not exist for job {job_id}."
        )

    # 3. Parse Meta & Result
    try:
        source_meta = SourceMetaBodyRequest.model_validate_json(job.meta_json)
        fit_result_payload = FitResultPayload.model_validate_json(job.result_json)
    except Exception as e:
        logger.exception(f"Failed to parse job JSONs for {job_id}: {e}")
        raise HTTPException(status_code=500, detail=f"Failed to parse job data: {e}")

    # 4. Update/Create SourceCatalog
    # Check if source exists
    source_id = source_meta.source_id
    source = catalog_session.get(SourceCatalog, source_id)

    if not source:
        # Create new source
        # Note: SourceCatalog requires ra, dec, pixel_x, pixel_y, ref_basename
        # fit_body.extraction.source_meta has these fields.
        # Ensure we handle potential Nones if the types mismatch, though simple cast should work if schema valid.

        # In SourceMetaBodyRequest: ra/dec/x/y are optional (None).
        # In SourceCatalog: ra/dec/pixel_x/pixel_y are required (non-None).
        # We must ensure they are present.
        if None in [
            source_meta.ra,
            source_meta.dec,
            source_meta.x,
            source_meta.y,
            source_meta.ref_basename,
        ]:
            raise HTTPException(
                status_code=400,
                detail="Source metadata is incomplete (ra, dec, x, y, ref_basename required for new catalog entry).",
            )

        source = SourceCatalog(
            id=source_id,
            ra=source_meta.ra,
            dec=source_meta.dec,
            pixel_x=int(round(source_meta.x)),
            pixel_y=int(round(source_meta.y)),
            ref_basename=source_meta.ref_basename,
            z=source_meta.z,
            user=job.user,
            tags=tags,
        )
        catalog_session.add(source)
    else:
        # Update existing source tags if provided? Or merge?
        # Requirement says "store into catalog.db", usually implies adding new fit result to it.
        # We can update tags if new ones key provided
        if tags:
            current_tags = set(source.tags)
            current_tags.update(tags)
            source.tags = list(current_tags)
            catalog_session.add(source)

    # 5. Create FitResult
    fit_result = FitResult(
        job_id=job_id,
        source_id=source_id,
        request_json=job.request_json,
        spectrum_json=job.spectrum_json,
        best_model_name=fit_result_payload.best_model_name,
        created_at=job.created_at,
    )
    catalog_session.add(fit_result)
    catalog_session.commit()
    catalog_session.refresh(fit_result)  # Get ID

    # 6. Create ModelResult & ModelComponent
    for model_name, res in fit_result_payload.results.items():
        is_best = model_name == fit_result_payload.best_model_name

        model_result = ModelResult(
            fit_result_id=fit_result.id,
            model_name=model_name,
            waic=res.waic,
            waic_se=res.waic_se,
            is_best=is_best,
            trace_file=res.trace_filename,
        )
        catalog_session.add(model_result)
        catalog_session.commit()
        catalog_session.refresh(model_result)

        # Components
        for comp in res.fitted_models:
            # We need to extract physical params (amplitude, fwhm) for searchability.
            # Mirror logic from get_fit_job_summary or direct extraction if model kind known.

            amp = None
            amp_err = None
            fwhm = None
            fwhm_err = None

            # Using GaussianPosterior / LinearPosterior logic if available
            # The 'comp' is likely a FitModel (FitGenericModel/FitGaussianModel/FitLinearModel)

            if comp.kind == "gaussian" and comp.posterior:
                amp = comp.posterior.amplitude
                amp_err = comp.posterior.amplitude_error
                fwhm = comp.posterior.fwhm_kms
                fwhm_err = comp.posterior.fwhm_kms_error

            # Parameters JSON is the full model dump
            params_json = comp.model_dump(mode="json")

            model_component = ModelComponent(
                model_result_id=model_result.id,
                component_name=comp.name,
                component_type=comp.kind,
                physical_name=None,  # User can update later? Or parse from name?
                amplitude=amp,
                amplitude_error=amp_err,
                fwhm_kms=fwhm,
                fwhm_kms_error=fwhm_err,
                parameters_json=params_json,
            )
            catalog_session.add(model_component)

    # 7. Commit & Update Status
    catalog_session.commit()

    job.status = JobStatus.saved
    cache_session.add(job)
    cache_session.commit()

    return {
        "status": "success",
        "message": f"Job {job_id} saved to catalog.",
        "source_id": source_id,
    }


@router.get("/", response_model=PaginatedCatalogResponse)
async def list_catalog(
    catalog_session: catalogSessionDep,
    page: Annotated[int, Query(ge=1)] = 1,
    page_size: Annotated[int, Query(ge=1, le=100)] = 20,
    sort_desc: Annotated[bool, Query()] = True,
    user: str | None = None,
):
    # Determine basic source list
    statement = select(SourceCatalog).options(
        selectinload(SourceCatalog.fit_results).selectinload(FitResult.model_results)
    )

    if user:
        statement = statement.where(SourceCatalog.user == user)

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

        fit_history = []

        if source.fit_results:
            # Sort by created_at desc
            runs = sorted(source.fit_results, key=lambda x: x.created_at, reverse=True)

            for run in runs:
                trace_url_dict = {}
                for m in run.model_results:
                    if m.trace_file:
                        trace_url_dict[m.model_name] = (
                            f"/assets/{run.job_id}/{m.trace_file}"
                        )

                fit_history.append(
                    FitResultSummary(
                        job_id=run.job_id,
                        created_at=run.created_at,
                        best_model_name=run.best_model_name,
                        trace_url_dict=trace_url_dict,
                    )
                )

        extra_fields = {"fit_history": fit_history}

        response_items.append(CatalogItemResponse(**item_data, **extra_fields))

    return PaginatedCatalogResponse(
        total=total, page=page, page_size=page_size, items=response_items
    )


@router.delete("/{source_id}/")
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

    # Delete asset files for all associated fit results
    # Each fit result has a UUID job_id layer
    for fit_res in source.fit_results:
        job_id = fit_res.job_id
        assets_plots_dir = settings.ASSETS_FITTING_PLOT_DIR / job_id
        assets_traces_dir = settings.ASSETS_FITTING_TRACE_DIR / job_id

        if assets_plots_dir.exists():
            shutil.rmtree(assets_plots_dir)
        if assets_traces_dir.exists():
            shutil.rmtree(assets_traces_dir)

    # Delete from database (Cascade should handle children)
    catalog_session.delete(source)
    catalog_session.commit()

    logger.info(f"Deleted source catalog entry {source_id}")

    return {
        "status": "success",
        "message": f"Deleted source {source_id} and associated assets.",
    }
