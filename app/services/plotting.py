import matplotlib

matplotlib.use("Agg")
from matplotlib import pyplot as plt
import seaborn as sns
import arviz as az
import numpy as np
from pathlib import Path
import logging
import io

from app.schemas import FitConfiguration, FitModel, PlotConfiguration

logger = logging.getLogger("noobackend.services.plotting")


def _get_model_params_from_trace(
    trace: az.InferenceData, fit_config: FitConfiguration
) -> list[FitModel]:
    """
    Extract median parameter values from the trace and return a list of FitModels
    populated with these values.
    """
    summary_df = az.summary(trace, kind="stats", hdi_prob=0.68, stat_focus="median")

    updated_models = []

    # Iterate through models in the configuration to preserve order and metadata
    for model_config in fit_config.models:
        if not model_config.active:
            continue

        # Create a deep copy to avoid modifying the original config in place side-effectually
        model = model_config.model_copy()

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
                f"Parameter not found in trace summary for model {model.name}: {e}. using default/initial values."
            )

        updated_models.append(model)

    return updated_models


def generate_default_fit_plot(
    wave: np.ndarray,
    flux: np.ndarray,
    err: np.ndarray,
    trace: az.InferenceData,
    fit_config: FitConfiguration,
    waic_info: dict[str, float] | None,
    save_path: Path,
):
    """
    Generate the default fit plot (legacy behavior).
    Visualizes Data (subtracted if model is marked), Individual Models, and Total Model.

    Args:
        trace: ArviZ InferenceData object for extracting posterior statistics
        fit_config: FitConfiguration containing model_name and models list (for structure, not values)
    """
    model_name = fit_config.model_name

    # Extract posterior median values from trace
    summary_df = az.summary(trace, kind="stats", hdi_prob=0.68, stat_focus="median")

    # 1. Prepare Data
    subtracted_flux = flux.copy()

    # Create a dense grid for smooth model plotting
    wave_dense = np.linspace(wave.min(), wave.max(), 1000)
    total_model_dense = np.zeros_like(wave_dense)
    plotted_models = []

    # Calculate model values using posterior median from trace
    for model in fit_config.models:
        if not model.active:
            continue

        # Get parameter values from trace summary
        try:
            if model.kind == "linear":
                k = float(summary_df.loc[f"{model.name}_k", "median"])
                b = float(summary_df.loc[f"{model.name}_b", "median"])
                x0 = model.x0  # x0 is fixed, not sampled

                # Calculate on original wave grid for subtraction
                y_model_orig = k * (wave - x0) + b
                # Calculate on dense grid for plotting
                y_model_dense = k * (wave_dense - x0) + b

            elif model.kind == "gaussian":
                amplitude = float(summary_df.loc[f"{model.name}_amplitude", "median"])
                mu = float(summary_df.loc[f"{model.name}_mu", "median"])
                sigma = float(summary_df.loc[f"{model.name}_sigma", "median"])

                # Calculate on original wave grid for subtraction
                y_model_orig = amplitude * np.exp(-0.5 * ((wave - mu) / sigma) ** 2)
                # Calculate on dense grid for plotting
                y_model_dense = amplitude * np.exp(
                    -0.5 * ((wave_dense - mu) / sigma) ** 2
                )
            else:
                logger.warning(f"Unknown model kind: {model.kind}, skipping.")
                continue

        except KeyError as e:
            logger.warning(f"Parameter not found in trace for model {model.name}: {e}")
            continue

        # Default Subtraction Logic: Always subtract models marked as 'subtracted'
        if model.subtracted:
            subtracted_flux -= y_model_orig
        else:
            # Default: Always show individual models
            plotted_models.append(
                {
                    "wave": wave_dense,
                    "flux": y_model_dense,
                    "name": model.name,
                    "color": model.color,
                }
            )
            total_model_dense += y_model_dense

    # 2. Plotting
    sns.set_theme(style="whitegrid")
    fig, ax = plt.subplots(figsize=(12, 7))

    # Plot Data
    ax.errorbar(
        wave,
        subtracted_flux,
        yerr=err,
        fmt="o",
        color="black",
        ecolor="gray",
        markersize=3,
        alpha=0.6,
        label="Data",
    )

    # Plot Individual Models
    for p_model in plotted_models:
        sns.lineplot(
            x=p_model["wave"],
            y=p_model["flux"],
            ax=ax,
            label=p_model["name"],
            color=p_model["color"],
            linestyle="--",
        )

    # Plot Total Model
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

    title = "Fit Result"
    if model_name:
        title += f": {model_name}"
    if waic_info:
        title += f" (WAIC: {waic_info.get('waic', 0):.2f} $\pm$ {waic_info.get('waic_se', 0):.2f})"

    ax.set_title(title)
    ax.legend()

    plt.tight_layout()
    plt.savefig(save_path)
    plt.close(fig)


def generate_custom_fit_plot(
    wave: np.ndarray,
    flux: np.ndarray,
    err: np.ndarray,
    spectrum_2d: np.ndarray | None,
    fitted_models: list[FitModel],
    waic_info: dict[str, float] | None,
    trace: az.InferenceData | None = None,
    config: PlotConfiguration | None = None,
    model_name: str | None = None,
) -> io.BytesIO:
    """
    Generate a custom fit plot with configurable parameters.
    """
    if config is None:
        config = PlotConfiguration()

    # 1. Prepare Data
    subtracted_flux = flux.copy()

    # Create a dense grid for smooth model plotting
    wave_dense = np.linspace(wave.min(), wave.max(), 1000)
    total_model_dense = np.zeros_like(wave_dense)
    plotted_models = []

    # Calculate model values
    for model in fitted_models:
        if not model.active:
            continue

        # Calculate on original wave grid for potential subtraction
        y_model_orig = np.zeros_like(wave)
        if model.kind == "linear":
            y_model_orig = model.k * (wave - model.x0) + model.b
        elif model.kind == "gaussian":
            y_model_orig = model.amplitude * np.exp(
                -0.5 * ((wave - model.mu) / model.sigma) ** 2
            )

        # Customized Subtraction Logic
        if model.subtracted and not config.show_subtracted_models:
            subtracted_flux -= y_model_orig
        else:
            # Calculate on dense grid
            y_model_dense = np.zeros_like(wave_dense)
            if model.kind == "linear":
                y_model_dense = model.k * (wave_dense - model.x0) + model.b
            elif model.kind == "gaussian":
                y_model_dense = model.amplitude * np.exp(
                    -0.5 * ((wave_dense - model.mu) / model.sigma) ** 2
                )

            if config.show_individual_models:
                plotted_models.append(
                    {
                        "wave": wave_dense,
                        "flux": y_model_dense,
                        "name": model.name,
                        "color": model.color,
                    }
                )
            total_model_dense += y_model_dense

    # 2. Plotting
    sns.set_theme(style="whitegrid")
    if config.theme == "dark":
        plt.style.use("dark_background")

    if spectrum_2d is not None and spectrum_2d.size > 0:
        fig, (ax_2d, ax) = plt.subplots(
            nrows=2,
            figsize=(12, 9),
            gridspec_kw={"height_ratios": [1, 4]},
            sharex=True,
        )
        spectrum_2d = np.nan_to_num(spectrum_2d, nan=0.0, posinf=0.0, neginf=0.0)
        vmin, vmax = np.nanpercentile(spectrum_2d, [5, 95])
        if vmin == vmax:
            vmin = float(np.nanmin(spectrum_2d))
            vmax = float(np.nanmax(spectrum_2d))
        extent = [wave.min(), wave.max(), 0, spectrum_2d.shape[0]]
        ax_2d.imshow(
            spectrum_2d,
            aspect="auto",
            origin="lower",
            extent=extent,
            cmap="magma",
            vmin=vmin,
            vmax=vmax,
        )
        ax_2d.set_ylabel("Spatial Pixel")
        ax_2d.set_title("2D Spectrum")
    else:
        fig, ax = plt.subplots(figsize=(12, 7))

    # Plot Posterior Predictive
    if (
        config.show_posterior_predictive
        and trace is not None
        and hasattr(trace, "posterior_predictive")
    ):
        try:
            az.plot_hdi(
                wave,
                trace.posterior_predictive,
                hdi_prob=0.95,
                color="gray",
                smooth=True,
                fill_kwargs={"alpha": 0.3, "label": "95% HDI"},
                ax=ax,
            )
        except Exception as e:
            logger.warning(f"Failed to plot posterior predictive: {e}")

    # Plot Data
    ax.errorbar(
        wave,
        subtracted_flux,
        yerr=err,
        fmt="o",
        color="black",
        ecolor="gray",
        markersize=3,
        alpha=0.6,
        label="Data",
    )

    # Plot Individual Models
    for p_model in plotted_models:
        sns.lineplot(
            x=p_model["wave"],
            y=p_model["flux"],
            ax=ax,
            label=p_model["name"],
            color=p_model["color"],
            linestyle="--",
        )

    # Plot Total Model
    sns.lineplot(
        x=wave_dense,
        y=total_model_dense,
        ax=ax,
        label="Total Model",
        color="red",
        linewidth=2,
        alpha=0.5,
    )

    # Limits
    if config.x_min is not None:
        ax.set_xlim(left=config.x_min)
    if config.x_max is not None:
        ax.set_xlim(right=config.x_max)
    if config.y_min is not None:
        ax.set_ylim(bottom=config.y_min)
    if config.y_max is not None:
        ax.set_ylim(top=config.y_max)

    ax.set_xlabel("Wavelength (um)")
    ax.set_ylabel("Flux")

    title = "Fit Result"
    if model_name:
        title += f": {model_name}"
    if waic_info:
        title += f" (WAIC: {waic_info.get('waic', 0):.2f} $\pm$ {waic_info.get('waic_se', 0):.2f})"

    ax.set_title(title)
    ax.legend()

    buf = io.BytesIO()
    plt.savefig(buf, format="png")
    plt.close(fig)
    buf.seek(0)
    return buf


def generate_comparison_plot(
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
        az.plot_compare(comparison_df, ax=ax, show=False, plot_ic_diff=True)
        ax.set_title(f"Model Comparison (Best Fit: {best_model_name})")

        plt.tight_layout()
        plt.savefig(save_path, bbox_inches="tight", dpi=150)
        plt.close(fig)


def generate_posterior_plot(
    trace: az.InferenceData,
    fit_config: FitConfiguration,
    save_path: Path,
):
    """
    Generate a corner plot or pair plot showing the posterior distributions.
    """
    var_names = []
    for model in fit_config.models:
        if not model.active:
            continue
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

    with sns.plotting_context("notebook", font_scale=1.2):
        # az.plot_pair creates a new figure usually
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
        plt.suptitle(f"Posterior Contours: {fit_config.model_name}", y=1.02)
        plt.savefig(save_path, bbox_inches="tight", dpi=150)
        plt.close()
