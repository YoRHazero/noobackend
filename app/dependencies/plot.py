from typing import Annotated
from fastapi import Depends, HTTPException, Query
import arviz as az
import numpy as np
import json

from app.dependencies.database import cacheSessionDep, catalogSessionDep
from app.dependencies.core import settingDep
from app.models.fitjob import FitJob
from app.models.catalog import FitResult
from app.schemas.fit import FitBodyRequest, FitResultPayload, JobStatus
from app.schemas.plot import PlotData
import logging

logger = logging.getLogger("noobackend.dependencies.plot")

# ---------------------------------- Helper ---------------------------------- #


def _load_trace(trace_path):
    return az.from_netcdf(str(trace_path))


def _parse_spectrum(spectrum_json: str):
    data = json.loads(spectrum_json)
    return (
        np.array(data["wavelength"]),
        np.array(data["flux_1d"]),
        np.array(data["error_1d"]),
        np.array(data["spectrum_2d"]) if data.get("spectrum_2d") else None,
    )


def _get_fit_config(fit_request: FitBodyRequest, model_name: str):
    for config in fit_request.fit:
        if config.model_name == model_name:
            return config
    raise HTTPException(
        status_code=404,
        detail=f"Model configuration '{model_name}' not found in request.",
    )


def _resolve_model_name(requested_name: str | None, best_name: str | None) -> str:
    if requested_name:
        return requested_name
    if best_name:
        return best_name
    raise HTTPException(
        status_code=400, detail="No model name provided and no best model determined."
    )


def _resolve_subtract_list(provided_list: list[str] | None, fit_config) -> list[str]:
    if provided_list is not None:
        return provided_list
    # Default: keys with subtracted=True
    return [m.name for m in fit_config.models if m.subtracted]


# ----------------------------------- Cache ---------------------------------- #


async def get_cache_plot_data(
    job_id: str,
    session: cacheSessionDep,
    settings: settingDep,
    model_name: str | None = Query(
        None, description="Model to plot. Defaults to best model."
    ),
    subtract_model_list: list[str] | None = Query(
        None, description="Models to subtract from data."
    ),
) -> PlotData:
    job = session.get(FitJob, job_id)
    if not job:
        raise HTTPException(status_code=404, detail=f"FitJob {job_id} not found.")

    if job.status not in (JobStatus.completed, JobStatus.saved):
        raise HTTPException(
            status_code=400, detail=f"Job not completed. Status: {job.status}"
        )

    if not job.result_json or not job.request_json or not job.spectrum_json:
        raise HTTPException(status_code=500, detail="Job data incomplete.")

    # Parse Data
    result_payload = FitResultPayload.model_validate_json(job.result_json)
    fit_request = FitBodyRequest.model_validate_json(job.request_json)
    wave, flux, err, spec2d = _parse_spectrum(job.spectrum_json)

    # Determine Model
    target_model_name = _resolve_model_name(model_name, result_payload.best_model_name)
    fit_config = _get_fit_config(fit_request, target_model_name)

    # Get Trace Info
    if target_model_name not in result_payload.results:
        raise HTTPException(
            status_code=404, detail=f"Result for model '{target_model_name}' not found."
        )

    result_info = result_payload.results[target_model_name]
    trace_path = settings.TEMP_FITTING_TRACE_DIR / job_id / result_info.trace_filename

    if not trace_path.exists():
        raise HTTPException(status_code=404, detail="Trace file not found on disk.")

    trace = _load_trace(trace_path)

    final_subtract_list = _resolve_subtract_list(subtract_model_list, fit_config)

    return PlotData(
        wave=wave,
        flux=flux,
        err=err,
        spectrum_2d=spec2d,
        fit_configuration=fit_config,
        trace=trace,
        subtract_model_list=final_subtract_list,
        best_model_name=result_payload.best_model_name,
    )


async def get_cache_comparison_data(
    job_id: str,
    session: cacheSessionDep,
    settings: settingDep,
) -> PlotData:
    job = session.get(FitJob, job_id)
    if not job:
        raise HTTPException(status_code=404, detail=f"FitJob {job_id} not found.")

    if job.status not in (JobStatus.completed, JobStatus.saved):
        raise HTTPException(
            status_code=400, detail=f"Job not completed. Status: {job.status}"
        )

    result_payload = FitResultPayload.model_validate_json(job.result_json)
    fit_request = FitBodyRequest.model_validate_json(job.request_json)
    wave, flux, err, spec2d = _parse_spectrum(job.spectrum_json)

    traces = {}
    for m_name, res in result_payload.results.items():
        t_path = settings.TEMP_FITTING_TRACE_DIR / job_id / res.trace_filename
        if t_path.exists():
            traces[m_name] = _load_trace(t_path)

    # Use the best model config as the 'main' config if needed, or just the first one
    best_name = result_payload.best_model_name
    fit_config = _get_fit_config(fit_request, best_name)

    return PlotData(
        wave=wave,
        flux=flux,
        err=err,
        spectrum_2d=spec2d,
        fit_configuration=fit_config,
        trace=traces,
        best_model_name=best_name,
    )


# ---------------------------------- Catalog --------------------------------- #


async def get_catalog_plot_data(
    job_id: str,
    session: catalogSessionDep,
    settings: settingDep,
    model_name: str | None = Query(None),
    subtract_model_list: list[str] | None = Query(None),
) -> PlotData:
    # job_id here refers to the FitResult.job_id (UUID)
    # We need to find FitResult by job_id
    from sqlmodel import select

    fit_result = session.exec(
        select(FitResult).where(FitResult.job_id == job_id)
    ).first()

    if not fit_result:
        raise HTTPException(
            status_code=404, detail=f"FitResult with job_id {job_id} not found."
        )

    if not fit_result.request_json or not fit_result.spectrum_json:
        raise HTTPException(status_code=500, detail="FitResult data incomplete.")

    fit_request = FitBodyRequest.model_validate_json(fit_result.request_json)
    wave, flux, err, spec2d = _parse_spectrum(fit_result.spectrum_json)

    target_model_name = _resolve_model_name(model_name, fit_result.best_model_name)
    fit_config = _get_fit_config(fit_request, target_model_name)

    # Find ModelResult
    model_result = next(
        (m for m in fit_result.model_results if m.model_name == target_model_name), None
    )
    if not model_result or not model_result.trace_file:
        raise HTTPException(
            status_code=404,
            detail=f"ModelResult '{target_model_name}' trace not found.",
        )

    # Trace file in assets
    trace_path = settings.ASSETS_FITTING_TRACE_DIR / job_id / model_result.trace_file

    if not trace_path.exists():
        raise HTTPException(
            status_code=404,
            detail=f"Trace file {model_result.trace_file} not found in assets.",
        )

    trace = _load_trace(trace_path)
    final_subtract_list = _resolve_subtract_list(subtract_model_list, fit_config)

    return PlotData(
        wave=wave,
        flux=flux,
        err=err,
        spectrum_2d=spec2d,
        fit_configuration=fit_config,
        trace=trace,
        subtract_model_list=final_subtract_list,
        best_model_name=fit_result.best_model_name,
    )


async def get_catalog_comparison_data(
    job_id: str,
    session: catalogSessionDep,
    settings: settingDep,
) -> PlotData:
    from sqlmodel import select

    fit_result = session.exec(
        select(FitResult).where(FitResult.job_id == job_id)
    ).first()

    if not fit_result:
        raise HTTPException(
            status_code=404, detail=f"FitResult with job_id {job_id} not found."
        )

    fit_request = FitBodyRequest.model_validate_json(fit_result.request_json)
    wave, flux, err, spec2d = _parse_spectrum(fit_result.spectrum_json)

    traces = {}
    for m_res in fit_result.model_results:
        if m_res.trace_file:
            t_path = settings.ASSETS_FITTING_TRACE_DIR / job_id / m_res.trace_file
            if t_path.exists():
                traces[m_res.model_name] = _load_trace(t_path)

    best_name = fit_result.best_model_name
    fit_config = _get_fit_config(fit_request, best_name)

    return PlotData(
        wave=wave,
        flux=flux,
        err=err,
        spectrum_2d=spec2d,
        fit_configuration=fit_config,
        trace=traces,
        best_model_name=best_name,
    )


# Type Aliases
cachePlotDataDep = Annotated[PlotData, Depends(get_cache_plot_data)]
cacheComparisonPlotDataDep = Annotated[PlotData, Depends(get_cache_comparison_data)]
catalogPlotDataDep = Annotated[PlotData, Depends(get_catalog_plot_data)]
catalogComparisonPlotDataDep = Annotated[PlotData, Depends(get_catalog_comparison_data)]
