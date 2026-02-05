from typing import Annotated
from fastapi import APIRouter, HTTPException, Body, Query
from sqlmodel import select, func, desc
from sqlalchemy.orm import selectinload
import shutil
import logging

from app.dependencies import cacheSessionDep, catalogSessionDep, settingDep
from app.models.fitjob import FitJob, JobStatus
from app.models.catalog import SourceCatalog, FitResult, ModelResult, ModelComponent
from app.schemas import (
    FitResultPayload,
    PaginatedCatalogResponse,
    CatalogItemResponse,
    FitResultSummary,
    FitBodyRequest,
)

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
    user: Annotated[str | None, Body(embed=True)] = None,
):
    """
    Save fitting results from temporary storage to permanent assets directory
    and transfer data from cache.db to catalog.db.
    """
    # 1. Retrieve fit job from cache.db
    job_record = cache_session.get(FitJob, job_id)
    if job_record is None:
        raise HTTPException(
            status_code=404, detail=f"Fit job with ID {job_id} not found in cache."
        )

    if job_record.status != JobStatus.completed:
        raise HTTPException(
            status_code=400,
            detail=f"Fit job {job_id} is not completed (status: {job_record.status}).",
        )

    if job_record.result_json is None:
        raise HTTPException(
            status_code=400, detail=f"Fit job {job_id} has no results to save."
        )

    if job_record.meta_json is None:
        raise HTTPException(
            status_code=400, detail=f"Fit job {job_id} has no metadata."
        )

    # 2. Parse payloads
    try:
        result_payload = FitResultPayload.model_validate_json(job_record.result_json)
        from app.schemas import SourceMetaBodyRequest

        source_meta = SourceMetaBodyRequest.model_validate_json(job_record.meta_json)

        # Also parse request to get priors for ModelComponent
        fit_body = FitBodyRequest.model_validate_json(job_record.request_json)

    except Exception as e:
        logger.exception(f"Failed to parse JSON for job {job_id}: {e}")
        raise HTTPException(
            status_code=500, detail=f"Failed to parse fit job data: {e}"
        )

    source_id = source_meta.source_id

    # Determine user: explicit arg > job owner > None
    final_user = user or job_record.user

    # 3. Create or update SourceCatalog entry
    source_catalog = catalog_session.get(SourceCatalog, source_id)

    if source_catalog is None:
        source_catalog = SourceCatalog(
            id=source_id,
            ra=source_meta.ra,
            dec=source_meta.dec,
            ref_basename=source_meta.ref_basename,
            pixel_x=int(source_meta.x) if source_meta.x is not None else 0,
            pixel_y=int(source_meta.y) if source_meta.y is not None else 0,
            tags=tags,
            z=source_meta.z,
            user=final_user,
        )
        catalog_session.add(source_catalog)
        catalog_session.flush()
        logger.info(f"Created new source catalog entry for {source_id}")
    else:
        logger.info(f"Source catalog entry already exists for {source_id}")
        if source_catalog.user is None and final_user is not None:
            source_catalog.user = final_user
            catalog_session.add(source_catalog)

    # 4. Create FitResult (The Run)
    fit_result = FitResult(
        source_id=source_id,
        job_id=job_id,
        best_model_name=result_payload.best_model_name,
        request_json=fit_body.model_dump(mode="json"),
    )
    catalog_session.add(fit_result)
    catalog_session.flush()  # Get fit_result.id

    # 5. Process Models and Components

    # Asset Directories
    # Structure: assets/fitting/trace/{job_id}
    # Note: We use job_id in path now to avoid collisions
    assets_traces_dir = settings.ASSETS_FITTING_TRACE_DIR / job_id
    temp_traces_dir = settings.TEMP_FITTING_TRACE_DIR / job_id

    assets_traces_dir.mkdir(parents=True, exist_ok=True)

    # Copy Assets (Traces only, plots are generated on-demand)
    if temp_traces_dir.exists():
        for f in temp_traces_dir.iterdir():
            if f.is_file():
                shutil.copy2(f, assets_traces_dir / f.name)

    # Populate Tables
    for model_name, res in result_payload.results.items():
        # Find corresponding fit config to get parameter structure
        _ = next((m for m in fit_body.fit if m.model_name == model_name), None)

        is_best = model_name == result_payload.best_model_name

        model_result = ModelResult(
            fit_result_id=fit_result.id,
            model_label=model_name,
            waic=res.waic,
            waic_se=res.waic_se,
            is_best=is_best,
            trace_file=res.trace_filename,
        )
        catalog_session.add(model_result)
        catalog_session.flush()

        # Populate Components
        # We need to map fitted_models (list of FitModel objects) to ModelComponent
        for model in res.fitted_models:
            # Note: We dump the WHOLE model to JSON to preserve priors etc.
            # This JSON includes 'posterior' now if present
            params_json = model.model_dump(mode="json")

            # Extract Values and Errors from model.posterior
            amplitude = None
            fwhm_kms = None

            amplitude_error = None
            fwhm_kms_error = None

            if model.posterior:
                # Gaussian Posterior
                if model.posterior.type == "gaussian":
                    amplitude = model.posterior.amplitude
                    fwhm_kms = model.posterior.fwhm_kms

                    amplitude_error = model.posterior.amplitude_error
                    fwhm_kms_error = model.posterior.fwhm_kms_error

                # Linear model: User requested to skip parameter promotion (allow fall through to None)

            component = ModelComponent(
                model_result_id=model_result.id,
                component_label=model.name,
                component_type=model.kind,
                amplitude=amplitude,
                amplitude_error=amplitude_error,
                fwhm_kms=fwhm_kms,
                fwhm_kms_error=fwhm_kms_error,
                parameters_json=params_json,
            )
            catalog_session.add(component)

    catalog_session.commit()
    logger.info(f"Saved fit result {job_id} for source {source_id}")

    return {
        "status": "success",
        "job_id": job_id,
        "source_id": source_id,
        "message": "Saved to catalog.",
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
                        trace_url_dict[m.model_label] = (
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
