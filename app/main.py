from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from pathlib import Path
from app.startup import lifespan
from app.routers import overview, image, wfss, source, fit, catalog, plot
from app.logconfig import setup_logging

app_description = """
## Noobackend API
The backend API for Noobrowser
"""
app = FastAPI(
    title="Noobackend API",
    description=app_description,
    lifespan=lifespan,
    version="0.1.0",
    contact={"name": "Chenghao Zhu", "email": "zchao@icrr.u-tokyo.ac.jp"},
)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # allow all origins (should be restricted in production)
    allow_credentials=False,  # when set to True, origin must not be "*"
    allow_methods=["*"],  # allow all HTTP methods
    allow_headers=["*"],  # allow all request headers
    expose_headers=[
        "x-data-width",
        "x-data-height",
        "x-data-dtype",
        "x-data-x-start",
        "x-data-y-start",
        "x-data-x-end",
        "x-data-y-end",
        "x-mask-format",
        "x-mask-frames",
    ],  # expose custom headers
)

BASE_DIR = Path(__file__).resolve().parent.parent
TEMP_DIR = BASE_DIR / "static" / "temp"
ASSETS_DIR = BASE_DIR / "assets"
if TEMP_DIR.exists():
    app.mount("/temp", StaticFiles(directory=TEMP_DIR), name="temp")
if ASSETS_DIR.exists():
    app.mount("/assets", StaticFiles(directory=ASSETS_DIR), name="assets")


@app.get("/")
async def root():
    return {"message": "Welcome to Noobackend API!"}


app.include_router(overview.router)
app.include_router(image.router)
app.include_router(wfss.router)
app.include_router(source.router)
app.include_router(fit.router)
app.include_router(catalog.router)
app.include_router(plot.router)
setup_logging()
