# Project Analysis: Noobackend

## General Overview
**Noobackend** is a FastAPI-based backend service for "Noobrowser," a web-based tool for visualizing and analyzing astronomical data, specifically **James Webb Space Telescope (JWST) Wide Field Slitless Spectroscopy (WFSS)** data.

The system handles:
1.  **Image Visualization**: Serving raw and processed astronomical images (Grism and Counterpart images).
2.  **Spectral Analysis**: Extracting 1D/2D spectra from source locations.
3.  **Model Fitting**: Running Bayesian MCMC spectral line fitting using PyMC.
4.  **Data Management**: Caching results and managing fit jobs.

## Directory Structure & Modules

### 1. Application Core (`app/`)
*   **`main.py`**: Entry point. Sets up the FastAPI app, CORS, static mounts (`/temp`, `/assets`), and includes routers.
*   **`config.py`**: Configuration management (paths, environment settings).
*   **`database.py`**: Database connection logic (`cache.db`, `catalog.db`) using SQLModel.
*   **`dependencies.py`**: FastAPI dependency injection. Handles loading heavy resources like `GrismBox` and `ClearBox` (wrappers around FITS data) and database sessions.
*   **`schemas.py`**: Pydantic models for API request/response validation. `FitResultPayload`, `ExtractionConfig`, etc.

### 2. Routers (`app/routers/`)
These modules define the HTTP API endpoints.

*   **`fit.py`** (`/fit`):
    *   **Purpose**: Manages spectral fitting jobs (long-running tasks).
    *   **Key Features**: Submits jobs to a `ProcessPoolExecutor`, checks status, and saves results to the permanent catalog.
    *   **Dependencies**: `services.linefit`, `models.fitjob`, `models.catalog`.
*   **`source.py`** (`/source`):
    *   **Purpose**: Source extraction and coordinate tools.
    *   **Key Features**: RA/Dec to pixel conversion (`source_position`), spectrum extraction (`extract_spectrum`, `dispersion_trace`).
    *   **Dependencies**: `jwstnoobfriend`, `astropy`.
*   **`image.py`** (`/image`):
    *   **Purpose**: "Counterpart" image visualization (direct imaging).
    *   **Key Features**: On-the-fly RGB PNG generation (`counterpart_png`), image cutouts, and footprints.
    *   **Dependencies**: `PIL`, `numpy`, `jwstnoobfriend`.
*   **`wfss.py`** (`/wfss`):
    *   **Purpose**: Grism image data handling.
    *   **Key Features**: Responding with raw binary array buffers (`grism_data`), calculating flux percentiles, handling standard star offsets.
    *   **Dependencies**: `numpy`.
*   **`overview.py`**: (Presumed) Project/Dataset metadata overview.

### 3. Services (`app/services/`)
Contains heavy business logic and scientific computation.

*   **`linefit.py`**:
    *   **Purpose**: The core scientific engine.
    *   **Functionality**:
        *   Extracts spectra using `jwstnoobfriend`.
        *   Constructs Bayesian models (Linear + Gaussian components) using `pymc`.
        *   Runs MCMC sampling (`pm.sample`).
        *   Calculates statistics (WAIC) and generates plots (Trace, Posterior, Comparison).
    *   **Key Libraries**: `pymc`, `arviz`, `seaborn`, `matplotlib`.
*   **`preloader.py`**: Background data preloading to improve UI responsiveness.
*   **`cleanup.py`**: Maintenance tasks.

### 4. Models (`app/models/`)
SQLModel (SQLAlchemy) definitions for the database.

*   **`fitjob.py`**: Tracks the state of async fit jobs (`pending`, `processing`, `completed`, `failed`).
*   **`catalog.py`**: Stores permanent scientific results (`SourceCatalog`, `SpectralFitResult`).

## Dependencies

### Internal / Local
*   **`jwstnoobfriend`**: A custom local package (located at `../jwstnoobfriend`) handling the low-level reading of JWST data structures ("Boxes", "FileGroups").

### External (Key Libraries)
*   **Web Framework**: `fastapi`, `uvicorn`, `pydantic-settings`.
*   **Data/Math**: `numpy` (heavy usage), `astropy` (coordinates).
*   **Database**: `sqlmodel`, `sqlalchemy`.
*   **Bayesian Inference**: `pymc` (No-U-Turn Sampler), `pytensor` (tensor backend), `arviz` (viz/stats).
*   **Visualization**: `matplotlib`, `seaborn`, `rich`.
*   **Caching**: `cachetools`.
