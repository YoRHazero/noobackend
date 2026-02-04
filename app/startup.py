from contextlib import asynccontextmanager
from cachetools import LRUCache
import anyio
from jwstnoobfriend.navigation import FileBox
from concurrent.futures import ProcessPoolExecutor

from fastapi import FastAPI
from app.config import get_env_settings
from app.services.cleanup import periodic_cleanup_task
from app.services.preloader import PreloaderService
from app.database import create_databases_and_tables
import logging

logger = logging.getLogger("noobackend.startup")


@asynccontextmanager
async def lifespan(app: FastAPI):
    settings = get_env_settings()
    app.state.settings = settings

    # -------------------------- Make Neccessary Folders ------------------------- #
    try:
        for folder in settings.APP_FOLDER_LIST:
            folder.mkdir(parents=True, exist_ok=True)
            logger.info(f"Ensured directory exists: {folder}")
    except Exception as e:
        logger.exception(f"Error creating necessary directories: {e}")
        raise e

    # ------------------------------ Create Database ----------------------------- #
    create_databases_and_tables()

    clear_box = FileBox.load(settings.clear_box_path)
    grism_box = FileBox.load(settings.grism_box_path)
    box_group = grism_box.group_by_pointing(
        stage_with_wcs=settings.grism_products_stage,
        overlap_fraction=0.75,
    )
    box_group = {i + 1: box for i, box in enumerate(box_group)}  # make keys 1-based

    app.state.clear_box = clear_box
    app.state.grism_box = grism_box
    app.state.box_group = box_group
    app.state.counterpart_cache = LRUCache(maxsize=5)
    app.state.grism_offset_cache = LRUCache(maxsize=len(grism_box))
    app.state.emission_mask_cache = LRUCache(maxsize=5)

    # -------------------------- Setup Preloader Service ------------------------- #
    preloader = PreloaderService(
        clear_box=clear_box,
        grism_box=grism_box,
        box_group=box_group,
        counterpart_cache=app.state.counterpart_cache,
        emission_mask_cache=app.state.emission_mask_cache,
        settings=settings,
    )
    app.state.preloader = preloader
    await preloader.start()

    # -------------------------- Setup Process Pool ------------------------- #
    app.state.process_pool = ProcessPoolExecutor(
        max_workers=settings.max_workers,
    )
    try:
        async with anyio.create_task_group() as tg:
            tg.start_soon(periodic_cleanup_task)
            yield
            tg.cancel_scope.cancel()
    finally:
        # Stop preloader service gracefully
        await app.state.preloader.stop()
        app.state.process_pool.shutdown(wait=False, cancel_futures=True)
