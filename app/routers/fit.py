import uuid
from fastapi import APIRouter, Request, HTTPException
from app.schemas import (
    FitJobStatusResponse,
    JobStatus,
    FitResultPayload,
)
from concurrent.futures import ProcessPoolExecutor

from app.dependencies import fitBodyDep, cacheSessionDep, settingDep
from app.models.fitjob import FitJob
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
    # Generate a unique Job ID for this run
    job_id = str(uuid.uuid4())

    # Create new job record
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
