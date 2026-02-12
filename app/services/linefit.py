from pydantic import TypeAdapter
import numpy as np
from sqlmodel import Session
from sqlalchemy.engine import Engine
import pymc as pm
import arviz as az
import json

from jwstnoobfriend.inference import (
    SpectralModelBuilder,
    DeterministicConfig,
    PriorConfig,
)

from app.config import EnvironmentSettings
from app.schemas.fit import (
    FitBodyRequest,
    FitConfiguration,
    JobStatus,
    FitResultPayload,
    SingleModelFitResult,
)
from app.schemas.fit_models import GaussianPosterior, LinearPosterior, PriorType
from app.database import get_cache_engine
from app.models.fitjob import FitJob
from app.services import spectrum

import logging

logger = logging.getLogger("noobackend.services.linefit")


def update_job_status(
    job_id: str,
    engine: Engine,
    status: JobStatus,
    result_payload: FitResultPayload | None = None,
    error: str | None = None,
    spectrum_json: str | None = None,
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
                if spectrum_json:
                    job.spectrum_json = spectrum_json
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
                    k_val = float(summary_df.loc[f"{model.name}_k", "median"])
                    b_val = float(summary_df.loc[f"{model.name}_b", "median"])
                    x0_val = (
                        model.x0
                    )  # Standard practice: use input value for fixed params

                    # Use HDI half-width as error estimate: (eti_84% - eti_16%) / 2
                    k_err = (
                        float(summary_df.loc[f"{model.name}_k", "eti_84%"])
                        - float(summary_df.loc[f"{model.name}_k", "eti_16%"])
                    ) / 2
                    b_err = (
                        float(summary_df.loc[f"{model.name}_b", "eti_84%"])
                        - float(summary_df.loc[f"{model.name}_b", "eti_16%"])
                    ) / 2
                    x0_err = None  # Fixed parameter has no error

                    model.posterior = LinearPosterior(
                        k=k_val,
                        b=b_val,
                        x0=x0_val,
                        k_error=k_err,
                        b_error=b_err,
                        x0_error=x0_err,
                    )

                elif model.kind == "gaussian":
                    amp_val = float(summary_df.loc[f"{model.name}_amplitude", "median"])
                    mu_val = float(summary_df.loc[f"{model.name}_mu", "median"])
                    sigma_val = float(summary_df.loc[f"{model.name}_sigma", "median"])

                    # Use HDI half-width as error estimate
                    amp_err = (
                        float(summary_df.loc[f"{model.name}_amplitude", "eti_84%"])
                        - float(summary_df.loc[f"{model.name}_amplitude", "eti_16%"])
                    ) / 2
                    mu_err = (
                        float(summary_df.loc[f"{model.name}_mu", "eti_84%"])
                        - float(summary_df.loc[f"{model.name}_mu", "eti_16%"])
                    ) / 2
                    sigma_err = (
                        float(summary_df.loc[f"{model.name}_sigma", "eti_84%"])
                        - float(summary_df.loc[f"{model.name}_sigma", "eti_16%"])
                    ) / 2

                    model.posterior = GaussianPosterior(
                        amplitude=amp_val,
                        mu=mu_val,
                        sigma=sigma_val,
                        amplitude_error=amp_err,
                        mu_error=mu_err,
                        sigma_error=sigma_err,
                    )
            except KeyError as e:
                logger.warning(
                    f"Parameter not found in summary for model {model.name}: {e}"
                )
    except Exception as e:
        logger.exception(f"Failed to calculate statistics: {e}")

    return {
        "waic": waic_value,
        "waic_se": waic_se,
        "fitted_models": updated_config.models,
    }


def _run_single_fit_job(
    job_id: str,
    wave: np.ndarray,
    flux: np.ndarray,
    err: np.ndarray,
    fit_config: FitConfiguration,
    settings: EnvironmentSettings,
) -> SingleModelFitResult | None:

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

    return SingleModelFitResult(
        model_name=fit_config.model_name,
        waic=statistics["waic"],
        waic_se=statistics["waic_se"],
        fitted_models=statistics["fitted_models"],
        trace_filename=trace_filename,
    )


def run_fit_job(
    job_id: str,
    request_json: str,
    settings: EnvironmentSettings,
):
    engine = get_cache_engine()
    try:
        # 1. Parse Request
        fit_request = FitBodyRequest.model_validate_json(request_json)

        # 2. Extract Spectrum (Once for all models)
        spectrum_data = spectrum.extract_spectrum(
            extraction_request=fit_request.extraction,
            fit_configs=fit_request.fit,
            settings=settings,
        )

        if spectrum_data is None:
            raise RuntimeError("Failed to extract spectrum (returned None).")

        # 3. Serialize Spectrum Logic
        # Convert numpy arrays to lists for JSON serialization
        def _to_list(arr):
            if isinstance(arr, np.ndarray):
                return arr.tolist()
            return arr

        spectrum_dict_for_json = {k: _to_list(v) for k, v in spectrum_data.items()}
        spectrum_json_str = json.dumps(spectrum_dict_for_json, ensure_ascii=False)

        # 4. Update Status to Processing with Spectrum
        update_job_status(
            job_id=job_id,
            engine=engine,
            status=JobStatus.processing,
            spectrum_json=spectrum_json_str,
        )

        # 5. Prepare Data for Fit
        wave = spectrum_data["wavelength"]
        flux = spectrum_data["flux_1d"]
        err = spectrum_data["error_1d"]

        fit_results_map = {}
        traces_map = {}  # To store traces for comparison

        best_waic = float("-inf")
        best_model_name = None
        for fit_config in fit_request.fit:
            try:
                result = _run_single_fit_job(
                    job_id=job_id,
                    wave=wave,
                    flux=flux,
                    err=err,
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
