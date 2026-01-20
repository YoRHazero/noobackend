import matplotlib

matplotlib.use("Agg")
from matplotlib import pyplot as plt
import seaborn as sns

from functools import lru_cache
from pathlib import Path
from pydantic import TypeAdapter
import numpy as np
from sqlmodel import Session
from sqlalchemy.engine import Engine
import pymc as pm
import arviz as az

from jwstnoobfriend.navigation import FileBox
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
        range_min = [model.range.min for model in fit_config.models if model.active]
        range_max = [model.range.max for model in fit_config.models if model.active]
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
        logger.error(
            "No extracted spectrum found for the given source and wavelength range."
        )
        return None
    combined_spectrum = grism_box.resample_and_combine(
        extracted_result, grid_strategy="median", combine_method="mean"
    )
    wave = combined_spectrum["wavelength"]
    flux_2d = combined_spectrum["spectrum_2d"]
    error_2d = combined_spectrum["error_2d"]

    flux_1d = np.nansum(flux_2d, axis=0)
    error_1d = np.sqrt(np.nansum(error_2d**2, axis=0))

    # Calculate median error from valid (positive) errors only
    # If there are many zeros (masked/invalid), the simple median might be 0, making the filter ineffective.
    positive_errors = error_1d[error_1d > 0]
    if len(positive_errors) > 0:
        median_error = np.nanmedian(positive_errors)
        # Filter out points with error < 10% of median (likely artifacts)
        valid_mask = (~np.isnan(flux_1d)) & (error_1d > 0.1 * median_error)
    else:
        # Fallback if no positive errors found
        valid_mask = (~np.isnan(flux_1d)) & (error_1d > 0)

    return {
        "wavelength": wave[valid_mask],
        "flux_1d": flux_1d[valid_mask],
        "error_1d": error_1d[valid_mask],
    }


def _apply_user_priors(
    builder: SpectralModelBuilder,
    fit_config: FitConfiguration,
):
    model_id_map = {model.id: model.name for model in fit_config.models}

    for model in fit_config.models:
        if not model.active:
            continue

        if model.priors:
            # Iterate over all fields in the priors object (e.g. k, b, amplitude, mu, sigma)
            # fit_prior here is a dictionary because we used model_dump()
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


def _generate_fit_plot(
    wave: np.ndarray[tuple[int]],
    flux: np.ndarray[tuple[int]],
    err: np.ndarray[tuple[int]],
    trace: az.InferenceData,
    fit_config: FitConfiguration,
    save_path: Path,
):
    # 1. Prepare Data for Plotting
    summary_statistics = _calculate_statistics(trace, fit_config)
    fitted_models = summary_statistics["posterior_median"]

    # Identify subtracted models
    subtracted_flux = flux.copy()

    # Create a dense grid for smooth model plotting
    wave_dense = np.linspace(wave.min(), wave.max(), 1000)

    total_model_dense = np.zeros_like(wave_dense)
    plotted_models = []

    # Calculate model values on original wave grid (for subtraction) and dense grid (for plotting)
    for model in fitted_models:
        if not model.active:
            continue

        # Calculate model on original wave grid for subtraction
        y_model_orig = np.zeros_like(wave)
        if model.kind == "linear":
            y_model_orig = model.k * wave + model.b
            if hasattr(model, "x0"):  # Handle potential x0 in linear model
                # Note: Standard linear model y = kx + b usually doesn't use x0,
                # but if your schema has it and you use it in builder, you should account for it.
                # Assuming simple y = k*x + b for now based on typical usage,
                # or y = k * (x - x0) + b if x0 implies a pivot.
                # Checking schema: FitLinearModel has x0.
                # Checking builder usage: builder.add_linear(..., x0=model.x0)
                # If x0 is used, the equation is typically k * (x - x0) + b
                y_model_orig = model.k * (wave - model.x0) + model.b

        elif model.kind == "gaussian":
            # Gaussian: A * exp(-0.5 * ((x - mu) / sigma)^2)
            y_model_orig = model.amplitude * np.exp(
                -0.5 * ((wave - model.mu) / model.sigma) ** 2
            )

        if model.subtracted:
            subtracted_flux -= y_model_orig
        else:
            # Calculate on dense grid for plotting
            y_model_dense = np.zeros_like(wave_dense)
            if model.kind == "linear":
                y_model_dense = model.k * (wave_dense - model.x0) + model.b
            elif model.kind == "gaussian":
                y_model_dense = model.amplitude * np.exp(
                    -0.5 * ((wave_dense - model.mu) / model.sigma) ** 2
                )

            plotted_models.append(
                {
                    "wave": wave_dense,
                    "flux": y_model_dense,
                    "name": model.name,
                    "color": model.color,
                }
            )
            total_model_dense += y_model_dense

    # 2. Plotting with Seaborn
    sns.set_theme(style="whitegrid")
    fig, ax = plt.subplots(figsize=(12, 7))

    # Plot Data (Points with Error Bars)
    # Seaborn doesn't have a direct equivalent to errorbar with 'step', so we use matplotlib's errorbar
    # but style it to look nice or use a scatterplot.
    # User requested: "points", implies scatter or errorbar.
    ax.errorbar(
        wave,
        subtracted_flux,
        yerr=err,
        fmt="o",
        color="black",
        ecolor="gray",
        markersize=3,
        alpha=0.6,
        label="Data (Subtracted)"
        if any(m.subtracted for m in fitted_models)
        else "Data",
    )

    # Plot Individual Models (Smooth Curves)
    for i, p_model in enumerate(plotted_models):
        sns.lineplot(
            x=p_model["wave"],
            y=p_model["flux"],
            ax=ax,
            label=p_model["name"],
            color=p_model["color"],
            linestyle="--",
        )

    # Plot Total Model (Smooth Curve)
    sns.lineplot(
        x=wave_dense,
        y=total_model_dense,
        ax=ax,
        label="Total Model",
        color="red",
        linewidth=2,
        alpha=0.5,
    )

    ax.set_xlabel("Wavelength (um)")
    ax.set_ylabel("Flux")

    waic = summary_statistics["waic"]
    waic_se = summary_statistics["waic_se"]
    ax.set_title(
        f"Fit Result: {fit_config.model_name} (WAIC: {waic:.2f} $\pm$ {waic_se:.2f})"
    )
    ax.legend()

    plt.tight_layout()
    plt.savefig(save_path)
    plt.close(fig)


def _generate_comparison_plot(
    traces: dict[str, az.InferenceData],
    save_path: Path,
):
    """
    Generate a comparison plot for multiple models using ArviZ.
    """
    if len(traces) < 2:
        return

    # Compare models using WAIC
    comparison_df = az.compare(traces, ic="waic", scale="deviance")

    # Identify the best model (lowest WAIC)
    best_model_name = comparison_df.index[0]

    with sns.plotting_context("notebook", font_scale=1.2):
        fig, ax = plt.subplots(figsize=(10, 6))
        az.plot_compare(comparison_df, ax=ax, show=True)
        ax.set_title(f"Model Comparison (Best Fit: {best_model_name})")

        plt.tight_layout()
        plt.savefig(save_path, bbox_inches="tight", dpi=150)
        plt.close(fig)


def _generate_posterior_plot(
    trace: az.InferenceData,
    fit_config: FitConfiguration,
    save_path: Path,
):
    """
    Generate a corner plot or pair plot showing the posterior distributions
    and correlations of the fitted parameters.
    """
    # Identify active parameters
    # The trace posterior variables are usually named like "modelname_paramname"
    # We can inspect the trace or build expected names from fit_config

    var_names = []
    for model in fit_config.models:
        if not model.active:
            continue
        # We need to match the variable names generated by SpectralModelBuilder
        # Typically: {model.name}_{param}
        # e.g. "line1_k", "line1_b" for linear
        # "gauss1_amplitude", "gauss1_mu", "gauss1_sigma" for gaussian
        if model.kind == "linear":
            var_names.extend([f"{model.name}_k", f"{model.name}_b"])
        elif model.kind == "gaussian":
            var_names.extend(
                [
                    f"{model.name}_amplitude",
                    f"{model.name}_mu",
                    f"{model.name}_fwhm_kms",
                ]
            )

    # Filter var_names to those actually present in the trace
    posterior_vars = list(trace.posterior.data_vars)
    plot_vars = [v for v in var_names if v in posterior_vars]

    if not plot_vars:
        logger.warning(
            f"No matching parameters found for result plot for {fit_config.model_name}"
        )
        return

    # Use arviz to plot
    # kind='kde' gives contours
    # marginals=True shows 1D distributions on diagonals
    with sns.plotting_context("notebook", font_scale=1.2):
        # Creating a figure explicitly to handle saving.
        # az.plot_pair returns an axes array or figure depending on backend.
        # For safer saving with matplotlib backend:
        az.plot_pair(
            trace,
            var_names=plot_vars,
            kind="kde",
            marginals=True,
            scatter_kwargs={"alpha": 0.5},
            kde_kwargs={"fill_last": False},
            textsize=12,
            point_estimate="median",
        )
        # az.plot_pair uses the current figure if not provided (or creates one)
        # We can just save the current figure.
        plt.suptitle(f"Posterior Contours: {fit_config.model_name}", y=1.02)
        plt.savefig(save_path, bbox_inches="tight", dpi=150)
        plt.close()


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

    wave = spectrum["wavelength"]
    flux = spectrum["flux_1d"]
    err = spectrum["error_1d"]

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

    plot_posterior_filename = f"{fit_config.model_name}_posterior.png"
    _generate_posterior_plot(
        trace=trace,
        fit_config=fit_config,
        save_path=plot_dir / plot_posterior_filename,
    )

    plot_url = f"/temp/fitting_plots/{job_id}/{plot_filename}"
    plot_posterior_url = f"/temp/fitting_plots/{job_id}/{plot_posterior_filename}"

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
                _generate_comparison_plot(traces_map, plot_dir / comp_filename)
                model_comparison_plot_url = (
                    f"/temp/fitting_plots/{job_id}/{comp_filename}"
                )
            except Exception as e:
                logger.error(f"Failed to generate comparison plot: {e}")

        final_payload = FitResultPayload(
            results=fit_results_map,
            best_model_name=best_model_name,
            model_comparison_plot_url=model_comparison_plot_url,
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
