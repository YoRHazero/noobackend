import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt
import seaborn as sns

from functools import lru_cache
from pathlib import Path
import numpy as np
from sqlmodel import Session
from sqlalchemy.engine import Engine
import pymc as pm
import arviz as az

from jwstnoobfriend.navigation import FileBox
from jwstnoobfriend.inference import SpectralModelBuilder

from app.config import EnvironmentSettings
from app.schemas import FitBodyRequest, FitConfiguration, ExtractionConfigBodyRequest, JobStatus, FitResultPayload, SingleModelFitResult
from app.database import get_cache_engine
from app.models.fitjob import FitJob

import logging
logger = logging.getLogger("noobackend.services.linefit")

def update_job_status(
    job_id: str,
    engine: Engine,
    status: JobStatus,
    result_payload: FitResultPayload | None = None,
    error: str | None = None,
):
    try:
        with Session(engine) as session:
            job = session.get(FitJob, job_id)
            if job:
                job.status = status
                if result_payload:
                    job.result_json = result_payload.model_dump_json()
                if error:
                    job.error_msg = error
                session.add(job)
                session.commit()
    except Exception as e:
        logger.exception(f"Failed to update job {job_id} status: {e}")

@lru_cache(maxsize=1)
def _load_box(box_path: Path) -> FileBox:
    return FileBox.load(filepath=box_path)

def _extract_spectrum(
    extraction_request: ExtractionConfigBodyRequest,
    fit_config: FitConfiguration,
    settings: EnvironmentSettings,
):
    grism_box = _load_box(settings.grism_box_path)
    extraction_config = extraction_request.extraction_config
    
    if extraction_config.wavelength_range is None:
        range_min = [
            model.range.min for model in fit_config.models if model.active
        ]
        range_max = [
            model.range.max for model in fit_config.models if model.active
        ]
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
        logger.error("No extracted spectrum found for the given source and wavelength range.")
        return None
    combined_spectrum = grism_box.resample_and_combine(
        extracted_result,
        grid_strategy="median",
        combine_method="mean"
    )
    wave = combined_spectrum['wavelength']
    flux_2d = combined_spectrum['spectrum_2d']
    error_2d = combined_spectrum['error_2d']
    
    flux_1d = np.nansum(flux_2d, axis=0)
    error_1d = np.sqrt(np.nansum(error_2d**2, axis=0))
    
    valid_mask = (~np.isnan(flux_1d)) & (error_1d > 0)
    
    return {
        "wavelength": wave[valid_mask],
        "flux_1d": flux_1d[valid_mask],
        "error_1d": error_1d[valid_mask],
    }

def _build_and_sample(
    wave: np.ndarray[tuple[int]],
    flux: np.ndarray[tuple[int]],
    err: np.ndarray[tuple[int]],
    fit_config: FitConfiguration,
):
    builder = SpectralModelBuilder(
        wave = wave,
        flux = flux,
        err = err,
        wave_unit_input="um",
        wave_unit_output="um",
    )
    for model in fit_config.models:
        if not model.active:
            continue
        
        if model.kind == "linear":
            linear_params = model.model_dump(
                include={"name", "k", "b", "x0"},
                exclude_none=True,
            )
            builder.add_linear(
                **linear_params
            )
        elif model.kind == "gaussian":
            gaussian_params = model.model_dump(
                include={"name", "amplitude", "mu", "sigma", "fwhm_kms_range"},
                exclude_none=True,
            )
            builder.add_gaussian(
                **gaussian_params
            )
        else:
            logger.warning(f"Unknown model kind: {model.kind}, skipping.")
        
    pymc_model = builder.build()
    with pymc_model:
        trace = pm.sample(
            draws=1000,
            tune=1000,
            chains=4,
            target_accept=0.9,
            cores=1,
            progressbar=False,
        )
        pm.compute_log_likelihood(trace, extend_inferencedata=True, progressbar=False)
        pm.sample_posterior_predictive(trace, extend_inferencedata=True, progressbar=False)
    
    return trace

def _calculate_statistics(
    trace: az.InferenceData,
    original_config: FitConfiguration,
):
    waic = az.waic(trace, scale="log")
    waic_value = float(waic.elpd_waic)
    waic_se = float(waic.se)
    
    updated_config = original_config.model_copy(deep=True)
    try:
        summary_df = az.summary(
            trace, 
            kind="stats",
            hdi_prob=0.68,
            stat_focus="median",
            )
        for model in updated_config.models:
            if not model.active:
                continue
            
            try:
                if model.kind == "linear":
                    model.k = float(summary_df.loc[f"{model.name}_k", "median"])
                    model.b = float(summary_df.loc[f"{model.name}_b", "median"])
                elif model.kind == "gaussian":
                    model.amplitude = float(summary_df.loc[f"{model.name}_amplitude", "median"])
                    model.mu = float(summary_df.loc[f"{model.name}_mu", "median"])
                    model.sigma = float(summary_df.loc[f"{model.name}_sigma", "median"])
            except KeyError as e:
                logger.warning(f"Parameter not found in summary for model {model.name}: {e}")
    except Exception as e:
        logger.exception(f"Failed to calculate statistics: {e}")
    
    return {
        "waic": waic_value,
        "waic_se": waic_se,
        "posterior_median": updated_config.models,
    }
    
def _generate_fit_plot(
    wave: np.ndarray[tuple[int]],
    flux: np.ndarray[tuple[int]],
    err: np.ndarray[tuple[int]],
    trace: az.InferenceData,
    fit_config: FitConfiguration,
    save_path: Path,
):
    fig, ax = plt.subplots(figsize=(10, 6))
    ax.step(wave, flux, where='mid', color='black', label="Data")
    ax.fill_between(wave, flux - err, flux + err, step='mid', color='gray', alpha=0.3, label="Error")
    if "y_model" in trace.posterior:
        model_trace = trace.posterior["y_model"].stack(draws=("chain", "draw")).values
    elif "y_obs" in trace.posterior_predictive:
        model_trace = trace.posterior_predictive["y_obs"].stack(draws=("chain", "draw")).values
    else:
        logger.warning("No model or observation trace found for plotting.")
        model_trace = None
    if model_trace is not None:
        median_model = np.median(model_trace, axis=1)
        hdi_bounds = az.hdi(model_trace.T, hdi_prob=0.68)
        ax.plot(wave, median_model, color='blue', label="Fitted Model")
        ax.fill_between(wave, hdi_bounds[:, 0], hdi_bounds[:, 1], color='blue', alpha=0.3, label="68% HDI")
    ax.set_xlabel("Wavelength (um)")
    ax.set_ylabel("Flux")
    ax.set_title(fit_config.model_name)
    ax.legend()
    plt.tight_layout()
    plt.savefig(save_path)
    plt.close(fig)
    
def _run_single_fit_job(
    job_id: str,
    extraction_request: ExtractionConfigBodyRequest,
    fit_config: FitConfiguration,
    settings: EnvironmentSettings,
) -> SingleModelFitResult | None:
    spectrum = _extract_spectrum(
        extraction_request=extraction_request,
        fit_config=fit_config,
        settings=settings,
    )
    if spectrum is None:
        logger.error(f"Failed to extract spectrum for job {job_id}.")
        return None
    
    wave = spectrum['wavelength']
    flux = spectrum['flux_1d']
    err = spectrum['error_1d']
    
    trace = _build_and_sample(
        wave=wave,
        flux=flux,
        err=err,
        fit_config=fit_config,
    )
    
    trace_dir = settings.TEMP_FITTING_TRACE_DIR / job_id
    trace_dir.mkdir(parents=True, exist_ok=True)
    trace_filename = f"{fit_config.model_name}.nc"
    trace.to_netcdf(str(trace_dir / trace_filename))
    
    plot_dir = settings.TEMP_FITTING_PLOT_DIR / job_id
    plot_dir.mkdir(parents=True, exist_ok=True)
    plot_filename = f"{fit_config.model_name}.png"
    _generate_fit_plot(
        wave=wave,
        flux=flux,
        err=err,
        trace=trace,
        fit_config=fit_config,
        save_path=plot_dir / plot_filename,
    )
    plot_url = f"/temp/fitting_plots/{job_id}/{plot_filename}"
    statistics = _calculate_statistics(
        trace=trace,
        original_config=fit_config,
    )
    
    return SingleModelFitResult(
        model_name=fit_config.model_name,
        waic=statistics["waic"],
        waic_se=statistics["waic_se"],
        fitted_models=statistics["posterior_median"],
        trace_filename=trace_filename,
        plot_file_url=plot_url,
    )
    

def run_fit_job(
    job_id: str,
    request_json: str,
    settings: EnvironmentSettings,
):
    engine = get_cache_engine()
    try:
        update_job_status(
            job_id=job_id,
            engine=engine,
            status=JobStatus.processing,
        )
        fit_request = FitBodyRequest.model_validate_json(request_json)
        fit_results_map = {}
        best_waic = float("-inf")
        best_model_name = None
        for fit_config in fit_request.fit:
            try:
                result = _run_single_fit_job(
                    job_id=job_id,
                    extraction_request=fit_request.extraction,
                    fit_config=fit_config,
                    settings=settings,
                )
                if result:
                    fit_results_map[result.model_name] = result
                    if result.waic > best_waic:
                        best_waic = result.waic
                        best_model_name = result.model_name
            except Exception as e:
                logger.exception(f"Error running fit for model {fit_config.model_name} in job {job_id}: {e}")
                continue
        if best_model_name is None:
            raise RuntimeError("All fitting models failed.")
        final_payload = FitResultPayload(
            results=fit_results_map,
            best_model_name=best_model_name,
        )
        update_job_status(
            job_id=job_id,
            engine=engine,
            status=JobStatus.completed,
            result_payload=final_payload,
        )
    except Exception as e:
        error_msg = f"Fit job {job_id} failed with error: {e}"
        logger.exception(error_msg)
        update_job_status(
            job_id=job_id,
            engine=engine,
            status=JobStatus.failed,
            error=error_msg,
        )