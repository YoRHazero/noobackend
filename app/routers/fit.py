import uuid
from fastapi import APIRouter, Request, HTTPException
from app.schemas.fit import (
    FitJobStatusResponse,
    FitJobSummaryResponse,
    JobStatus,
    FitResultPayload,
    ModelSummary,
    ComponentSummary,
    FitSourceSummary,
    SourceMetaBodyRequest,
)
from concurrent.futures import ProcessPoolExecutor

from app.dependencies import fitBodyDep, cacheSessionDep, settingDep
from app.models.fitjob import FitJob
from app.services.linefit import run_fit_job
from sqlmodel import select, desc
from astropy.coordinates import SkyCoord
import astropy.units as u
import logging

logger = logging.getLogger("noobackend.routers.fit")
router = APIRouter(
    prefix="/fit",
    tags=["fit"],
)


@router.post("/submit/", response_model=FitJobStatusResponse)
@router.post("/submit/{user}/", response_model=FitJobStatusResponse)
async def submit_fit_job(
    request: Request,
    fit_body: fitBodyDep,
    settings: settingDep,
    cache_session: cacheSessionDep,
    user: str | None = None,
):
    # Generate a unique Job ID for this run
    job_id = str(uuid.uuid4())

    # Create new job record
    job_record = FitJob(
        id=job_id,
        status=JobStatus.pending,
        request_json=fit_body.model_dump_json(),
        meta_json=fit_body.extraction.source_meta.model_dump_json(),
        user=user,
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

    return FitJobStatusResponse(job_id=job_id, status=job_record.status, error=None)


@router.get("/jobs/", response_model=list[FitJobStatusResponse])
async def list_fit_jobs(
    cache_session: cacheSessionDep,
    user: str | None = None,
    limit: int = 50,
):
    """
    List fit jobs. Optional filter by user.
    Returns basic status info.
    """

    statement = select(FitJob).order_by(desc(FitJob.created_at)).limit(limit)

    if user:
        statement = statement.where(FitJob.user == user)

    jobs = cache_session.exec(statement).all()

    response = []
    for job in jobs:
        response.append(
            FitJobStatusResponse(job_id=job.id, status=job.status, error=job.error_msg)
        )
    return response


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

    error = None

    if job_record.status == JobStatus.failed and job_record.error_msg is not None:
        error = job_record.error_msg

    return FitJobStatusResponse(job_id=job_id, status=job_record.status, error=error)


@router.get("/summary/{job_id}/", response_model=FitJobSummaryResponse)
async def get_fit_job_summary(
    job_id: str,
    cache_session: cacheSessionDep,
):
    """
    Get detailed scientific summary of a completed fit job.
    Parses the internal result JSON into a clean summary structure.
    """
    try:
        job_record = cache_session.get(FitJob, job_id)
    except Exception as e:
        logger.exception(f"Failed to retrieve fit job {job_id} from cache: {e}")
        raise HTTPException(status_code=500, detail="Database access failed")

    if job_record is None:
        raise HTTPException(
            status_code=404, detail=f"Fit job with ID {job_id} not found."
        )

    if job_record.status != JobStatus.completed:
        raise HTTPException(
            status_code=400,
            detail=f"Job {job_id} is not completed (status: {job_record.status})",
        )

    if not job_record.result_json:
        raise HTTPException(
            status_code=500, detail=f"Job {job_id} completed but has no result data."
        )

    try:
        # 1. Parse internal payload
        internal_payload = FitResultPayload.model_validate_json(job_record.result_json)

        # 2. Transform to Summary
        summary_results = []
        for model_name, res in internal_payload.results.items():
            components = []
            for model in res.fitted_models:
                # Extract Amplitude & FWHM if available (Gaussian)
                amp = None
                amp_err = None
                fwhm = None
                fwhm_err = None
                center = None
                center_err = None

                if model.kind == "gaussian" and model.posterior:
                    # Use properties from GaussianPosterior
                    amp = model.posterior.amplitude
                    amp_err = model.posterior.amplitude_error
                    fwhm = model.posterior.fwhm_kms
                    fwhm_err = model.posterior.fwhm_kms_error

                    center = model.posterior.mu
                    center_err = model.posterior.mu_error
                elif model.kind == "linear" and model.posterior:
                    # For linear, we might want center/offset?
                    # LinearPosterior has k, b, x0.
                    pass

                # ComponentSummary
                comp = ComponentSummary(
                    name=model.name,
                    component_type=model.kind,
                    amplitude=amp,
                    amplitude_error=amp_err,
                    fwhm_kms=fwhm,
                    fwhm_kms_error=fwhm_err,
                    center=center,
                    center_error=center_err,
                )
                components.append(comp)

            # Determine is_best
            is_best = model_name == internal_payload.best_model_name

            m_sum = ModelSummary(
                model_name=model_name,
                waic=res.waic,
                waic_se=res.waic_se,
                is_best=is_best,
                components=components,
            )
            summary_results.append(m_sum)

        # 3. Construct Source Summary
        source_summary = None
        if job_record.meta_json:
            try:
                meta = SourceMetaBodyRequest.model_validate_json(job_record.meta_json)

                ra_hms = None
                dec_dms = None
                if meta.ra is not None and meta.dec is not None:
                    sky_coord = SkyCoord(meta.ra, meta.dec, unit=u.deg)
                    ra_hms = sky_coord.ra.to_string(
                        unit="hourangle", sep=":", precision=3
                    )
                    dec_dms = sky_coord.dec.to_string(
                        sep=":", precision=2, alwayssign=True
                    )

                source_summary = FitSourceSummary(
                    source_id=meta.source_id,
                    ra=meta.ra,
                    dec=meta.dec,
                    ra_hms=ra_hms,
                    dec_dms=dec_dms,
                    x=meta.x,
                    y=meta.y,
                    z=meta.z,
                    ref_basename=meta.ref_basename,
                    group_id=meta.group_id,
                )
            except Exception as e:
                logger.warning(f"Failed to parse source metadata for job {job_id}: {e}")

        return FitJobSummaryResponse(
            job_id=job_id,
            created_at=str(job_record.created_at),
            best_model_name=internal_payload.best_model_name,
            results=summary_results,
            source=source_summary,
        )

    except Exception as e:
        logger.exception(f"Failed to generate summary for job {job_id}: {e}")
        raise HTTPException(status_code=500, detail=f"Failed to generate summary: {e}")


@router.delete("/fitjob/{job_id}/")
def delete_fit_job_from_cache(
    job_id: str,
    cache_session: cacheSessionDep,
):
    """
    Delete a fit job from the cache/database.
    """
    try:
        job_record = cache_session.get(FitJob, job_id)
    except Exception as e:
        logger.exception(f"Failed to retrieve fit job {job_id} from cache: {e}")
        raise HTTPException(status_code=500, detail="Database access failed")

    if job_record is None:
        raise HTTPException(
            status_code=404, detail=f"Fit job with ID {job_id} not found."
        )

    try:
        cache_session.delete(job_record)
        cache_session.commit()
    except Exception as e:
        logger.exception(f"Failed to delete fit job {job_id} from cache: {e}")
        cache_session.rollback()
        raise HTTPException(
            status_code=500, detail="Failed to delete fit job from cache"
        )

    return {"detail": f"Fit job {job_id} deleted successfully."}
