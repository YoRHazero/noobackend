from pydantic import TypeAdapter
import numpy as np
from sqlmodel import Session
from sqlalchemy.engine import Engine
import pymc as pm
import arviz as az

from jwstnoobfriend.inference import (
    SpectralModelBuilder,
    DeterministicConfig,
    PriorConfig,
)

from app.config import EnvironmentSettings
from app.schemas import (
    FitBodyRequest,
    FitConfiguration,
    ExtractionConfigBodyRequest,
    JobStatus,
    FitResultPayload,
    SingleModelFitResult,
    PriorType,
)
from app.database import get_cache_engine
from app.models.fitjob import FitJob
from app.services import spectrum, plotting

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


def _apply_user_priors(
    builder: SpectralModelBuilder,
    fit_config: FitConfiguration,
):
    model_id_map = {model.id: model.name for model in fit_config.models}

    for model in fit_config.models:
        if not model.active:
            continue

        if model.priors:
            # Iterate over all fields in the priors object
            for param_key, fit_prior in model.priors.model_dump(
                exclude_none=True
            ).items():
                if fit_prior is None:
                    continue

                full_param_name = f"{model.name}_{param_key}"
                prior_config: PriorConfig

                # Convert FitPrior (API Schema) to PriorConfig (Inference Schema)
                if fit_prior["type"] == PriorType.Deterministic:
                    # For deterministic priors, we need to resolve the reference parameter name
                    ref_model_name = model_id_map.get(fit_prior["refModelId"])
                    if ref_model_name is None:
                        logger.warning(
                            f"Reference model ID {fit_prior['refModelId']} not found for deterministic prior {full_param_name}, skipping."
                        )
                        continue

                    # refParam is optional, if None use param_key
                    ref_param = (
                        fit_prior.get("refParam")
                        if fit_prior.get("refParam")
                        else param_key
                    )
                    ref_param_key = f"{ref_model_name}_{ref_param}"

                    prior_config = DeterministicConfig(
                        type="Deterministic",
                        mode=fit_prior["mode"],
                        ref_param_key=ref_param_key,  # Link to the internal key name
                        value=fit_prior["value"],
                    )
                else:
                    # Use TypeAdapter for standard priors (Fixed, Uniform, Normal, TruncatedNormal)
                    try:
                        prior_config = TypeAdapter(PriorConfig).validate_python(
                            fit_prior
                        )
                    except Exception as e:
                        logger.warning(
                            f"Failed to validate prior for {full_param_name}: {e}. Skipping."
                        )
                        continue

                try:
                    builder.update_prior_config(full_param_name, prior_config)
                except KeyError as e:
                    logger.warning(f"Failed to update prior for {full_param_name}: {e}")


def _build_and_sample(
    wave: np.ndarray[tuple[int]],
    flux: np.ndarray[tuple[int]],
    err: np.ndarray[tuple[int]],
    fit_config: FitConfiguration,
):
    builder = SpectralModelBuilder(
        wave=wave,
        flux=flux,
        err=err,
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
            builder.add_linear(**linear_params)
        elif model.kind == "gaussian":
            gaussian_params = model.model_dump(
                include={"name", "amplitude", "mu", "sigma"},
                exclude_none=True,
            )
            builder.add_gaussian(**gaussian_params)
        else:
            logger.warning(f"Unknown model kind: {model.kind}, skipping.")

    _apply_user_priors(builder, fit_config)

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
        pm.sample_posterior_predictive(
            trace, extend_inferencedata=True, progressbar=False
        )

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
                    model.amplitude = float(
                        summary_df.loc[f"{model.name}_amplitude", "median"]
                    )
                    model.mu = float(summary_df.loc[f"{model.name}_mu", "median"])
                    model.sigma = float(summary_df.loc[f"{model.name}_sigma", "median"])
            except KeyError as e:
                logger.warning(
                    f"Parameter not found in summary for model {model.name}: {e}"
                )
    except Exception as e:
        logger.exception(f"Failed to calculate statistics: {e}")

    return {
        "waic": waic_value,
        "waic_se": waic_se,
        "posterior_median": updated_config.models,
    }


def _run_single_fit_job(
    job_id: str,
    extraction_request: ExtractionConfigBodyRequest,
    fit_config: FitConfiguration,
    settings: EnvironmentSettings,
) -> SingleModelFitResult | None:
    # Use new spectrum service
    spectrum_data = spectrum.extract_spectrum(
        extraction_request=extraction_request,
        fit_config=fit_config,
        settings=settings,
    )
    if spectrum_data is None:
        logger.error(f"Failed to extract spectrum for job {job_id}.")
        return None

    wave = spectrum_data["wavelength"]
    flux = spectrum_data["flux_1d"]
    err = spectrum_data["error_1d"]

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

    statistics = _calculate_statistics(
        trace=trace,
        original_config=fit_config,
    )

    plot_dir = settings.TEMP_FITTING_PLOT_DIR / job_id
    plot_dir.mkdir(parents=True, exist_ok=True)
    plot_filename = f"{fit_config.model_name}.png"

    # Use new plotting service
    # Default fit plot explicitly requires trace and fit_config to act on posterior
    plotting.generate_default_fit_plot(
        wave=wave,
        flux=flux,
        err=err,
        trace=trace,
        fit_config=fit_config,
        waic_info={"waic": statistics["waic"], "waic_se": statistics["waic_se"]},
        save_path=plot_dir / plot_filename,
    )

    plot_posterior_filename = f"{fit_config.model_name}_posterior.png"
    plotting.generate_posterior_plot(
        trace=trace,
        fit_config=fit_config,
        save_path=plot_dir / plot_posterior_filename,
    )

    plot_url = f"/temp/fitting_plots/{job_id}/{plot_filename}"
    plot_posterior_url = f"/temp/fitting_plots/{job_id}/{plot_posterior_filename}"

    return SingleModelFitResult(
        model_name=fit_config.model_name,
        waic=statistics["waic"],
        waic_se=statistics["waic_se"],
        fitted_models=statistics["posterior_median"],
        trace_filename=trace_filename,
        plot_file_url=plot_url,
        plot_posterior_url=plot_posterior_url,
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
        traces_map = {}  # To store traces for comparison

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

                    # Load trace for comparison
                    trace_path = (
                        settings.TEMP_FITTING_TRACE_DIR / job_id / result.trace_filename
                    )
                    if trace_path.exists():
                        traces_map[result.model_name] = az.from_netcdf(str(trace_path))

            except Exception as e:
                logger.exception(
                    f"Error running fit for model {fit_config.model_name} in job {job_id}: {e}"
                )
                continue

        if best_model_name is None:
            raise RuntimeError("All fitting models failed.")

        # Generate comparison plot if valid
        model_comparison_plot_url = None
        if len(traces_map) >= 2:
            try:
                plot_dir = settings.TEMP_FITTING_PLOT_DIR / job_id
                plot_dir.mkdir(parents=True, exist_ok=True)
                comp_filename = "model_comparison.png"
                # Use new plotting service
                plotting.generate_comparison_plot(traces_map, plot_dir / comp_filename)
                model_comparison_plot_url = (
                    f"/temp/fitting_plots/{job_id}/{comp_filename}"
                )
            except Exception as e:
                logger.error(f"Failed to generate comparison plot: {e}")

        final_payload = FitResultPayload(
            results=fit_results_map,
            best_model_name=best_model_name,
            model_comparison_plot_url=model_comparison_plot_url or "",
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
