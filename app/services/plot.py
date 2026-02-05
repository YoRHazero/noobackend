import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
import arviz as az
import io
import logging
from app.schemas.fit import FitConfiguration

logger = logging.getLogger("noobackend.services.plot")


def plot_fitted_model(
    wave: np.ndarray,
    flux: np.ndarray,
    err: np.ndarray,
    spectrum_2d: np.ndarray | None,
    fit_configuration: FitConfiguration,
    trace: az.InferenceData,
    subtract_model_list: list[str] | None = None,
) -> io.BytesIO:
    """
    Generate a 3-panel plot:
    1. Top: 2D Spectrum (Image)
    2. Middle: 1D Spectrum (Data + Models)
    3. Bottom: Residuals (Data - Total Model)

    Height ratios: [1, 4, 1]
    """

    # --- 1. Calculate Models ---
    if subtract_model_list is None:
        subtract_model_list = []
    wave_dense = np.linspace(wave.min(), wave.max(), 1000)
    total_model_dense = np.zeros_like(wave_dense)
    total_model_orig = np.zeros_like(wave)  # For residual calculation
    flux_to_show = flux.copy()

    plotted_models = []

    summary_df = az.summary(trace, kind="stats", hdi_prob=0.68, stat_focus="median")

    for model in fit_configuration.models:
        if not model.active:
            continue

        # Get parameters from trace
        try:
            if model.kind == "linear":
                k = float(summary_df.loc[f"{model.name}_k", "median"])
                b = float(summary_df.loc[f"{model.name}_b", "median"])
                x0 = model.x0

            elif model.kind == "gaussian":
                amplitude = float(summary_df.loc[f"{model.name}_amplitude", "median"])
                mu = float(summary_df.loc[f"{model.name}_mu", "median"])
                sigma = float(summary_df.loc[f"{model.name}_sigma", "median"])

        except KeyError:
            logger.exception(f"Parameter not found for model {model.name}")
            raise ValueError(f"Parameter not found for model {model.name}")

        # Calculate Flux
        if model.kind == "linear":
            y_dense = k * (wave_dense - x0) + b
            y_orig = k * (wave - x0) + b

        elif model.kind == "gaussian":
            y_dense = amplitude * np.exp(-0.5 * ((wave_dense - mu) / sigma) ** 2)
            y_orig = amplitude * np.exp(-0.5 * ((wave - mu) / sigma) ** 2)

        else:
            logger.exception(f"Unknown model kind: {model.kind}")
            raise ValueError(f"Unknown model kind: {model.kind}")

        if model.name in subtract_model_list:
            flux_to_show -= y_orig
        else:
            plotted_models.append(
                {
                    "name": model.name,
                    "color": model.color,
                    "wave": wave_dense,
                    "flux": y_dense,
                }
            )

            total_model_dense += y_dense
            total_model_orig += y_orig

    # --- 2. Plotting Setup ---
    sns.set_theme(style="whitegrid")

    fig, axes = plt.subplots(
        nrows=3, figsize=(12, 10), gridspec_kw={"height_ratios": [1, 4, 1]}, sharex=True
    )

    ax_2d, ax_main, ax_res = axes

    # --- Top Panel: 2D Spectrum ---
    if spectrum_2d is not None and spectrum_2d.size > 0:
        spectrum_2d_clean = np.nan_to_num(spectrum_2d, nan=0.0, posinf=0.0, neginf=0.0)
        vmin, vmax = np.nanpercentile(spectrum_2d_clean, [1, 99])
        if vmin == vmax:
            vmin, vmax = np.min(spectrum_2d_clean), np.max(spectrum_2d_clean)

        extent = [wave.min(), wave.max(), 0, spectrum_2d.shape[0]]

        ax_2d.imshow(
            spectrum_2d_clean,
            aspect="auto",
            origin="lower",
            extent=extent,
            cmap="magma",
            vmin=vmin,
            vmax=vmax,
        )
        ax_2d.grid(False)
    else:
        ax_2d.text(0.5, 0.5, "No 2D Spectrum Available", ha="center", va="center")
        ax_2d.set_yticks([])

    # --- Middle Panel: 1D Data + Models ---

    # Plot Data
    ax_main.errorbar(
        wave,
        flux_to_show,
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
            ax=ax_main,
            label=p_model["name"],
            color=p_model["color"],
            linestyle="--",
            linewidth=1.5,
        )

    # Plot Total Model
    sns.lineplot(
        x=wave_dense,
        y=total_model_dense,
        ax=ax_main,
        label="Total Model",
        color="red",
        linewidth=2,
        alpha=0.8,
    )

    ax_main.set_ylabel("Flux")
    ax_main.legend()

    # --- Bottom Panel: Residuals ---
    residual = flux_to_show - total_model_orig

    ax_res.errorbar(
        wave,
        residual,
        yerr=err,
        fmt="o",
        color="black",
        ecolor="gray",
        markersize=3,
        alpha=0.6,
    )

    # Horizontal line at 0
    ax_res.axhline(0, color="gray", linestyle="--", linewidth=1.5)

    ax_res.set_ylabel("Residual")
    ax_res.set_xlabel("Wavelength (um)")

    # --- Final Touches ---
    plt.tight_layout()

    buf = io.BytesIO()
    plt.savefig(buf, format="png", dpi=100)
    plt.close(fig)
    buf.seek(0)
    return buf


def plot_model_comparison(
    traces: dict[str, az.InferenceData],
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
        buf = io.BytesIO()
        plt.savefig(buf, format="png", dpi=100)
        plt.close(fig)
        buf.seek(0)
        return buf


def plot_posterior(
    trace: az.InferenceData,
    fit_config: FitConfiguration,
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
        plt.tight_layout()
        buf = io.BytesIO()
        plt.savefig(buf, format="png", dpi=100)
        plt.close()
        buf.seek(0)
        return buf


def plot_trace(trace: az.InferenceData):
    with sns.plotting_context("notebook", font_scale=1.2):
        az.plot_trace(trace)
        plt.tight_layout()
        buf = io.BytesIO()
        plt.savefig(buf, format="png", dpi=100)
        plt.close()
        buf.seek(0)
        return buf
