from fastapi import APIRouter, Response
import logging

from app.dependencies.plot import (
    cachePlotDataDep,
    cacheComparisonPlotDataDep,
    catalogPlotDataDep,
    catalogComparisonPlotDataDep,
)
from app.services.plot import (
    plot_fitted_model,
    plot_posterior,
    plot_trace,
    plot_model_comparison,
)

logger = logging.getLogger("noobackend.routers.plot")
router = APIRouter(
    prefix="/plot",
    tags=["plot"],
)

# ----------------------------------- Cache ---------------------------------- #


@router.get("/cache/{job_id}/spectrum")
async def plot_cache_spectrum(data: cachePlotDataDep):
    buf = plot_fitted_model(
        wave=data.wave,
        flux=data.flux,
        err=data.err,
        spectrum_2d=data.spectrum_2d,
        fit_configuration=data.fit_configuration,
        trace=data.trace,
        subtract_model_list=data.subtract_model_list,
    )
    return Response(content=buf.read(), media_type="image/png")


@router.get("/cache/{job_id}/posterior")
async def plot_cache_posterior(data: cachePlotDataDep):
    buf = plot_posterior(
        trace=data.trace,
        fit_config=data.fit_configuration,
    )
    return Response(content=buf.read(), media_type="image/png")


@router.get("/cache/{job_id}/trace")
async def plot_cache_trace(data: cachePlotDataDep):
    buf = plot_trace(trace=data.trace)
    return Response(content=buf.read(), media_type="image/png")


@router.get("/cache/{job_id}/comparison")
async def plot_cache_comparison(data: cacheComparisonPlotDataDep):
    buf = plot_model_comparison(traces=data.trace)
    if not buf:
        return Response(status_code=204)  # No comparison available (e.g. only 1 model)
    return Response(content=buf.read(), media_type="image/png")


# ---------------------------------- Catalog --------------------------------- #


@router.get("/catalog/{job_id}/spectrum")
async def plot_catalog_spectrum(data: catalogPlotDataDep):
    buf = plot_fitted_model(
        wave=data.wave,
        flux=data.flux,
        err=data.err,
        spectrum_2d=data.spectrum_2d,
        fit_configuration=data.fit_configuration,
        trace=data.trace,
        subtract_model_list=data.subtract_model_list,
    )
    return Response(content=buf.read(), media_type="image/png")


@router.get("/catalog/{job_id}/posterior")
async def plot_catalog_posterior(data: catalogPlotDataDep):
    buf = plot_posterior(
        trace=data.trace,
        fit_config=data.fit_configuration,
    )
    return Response(content=buf.read(), media_type="image/png")


@router.get("/catalog/{job_id}/trace")
async def plot_catalog_trace(data: catalogPlotDataDep):
    buf = plot_trace(trace=data.trace)
    return Response(content=buf.read(), media_type="image/png")


@router.get("/catalog/{job_id}/comparison")
async def plot_catalog_comparison(data: catalogComparisonPlotDataDep):
    buf = plot_model_comparison(traces=data.trace)
    if not buf:
        return Response(status_code=204)
    return Response(content=buf.read(), media_type="image/png")
