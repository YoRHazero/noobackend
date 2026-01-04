import time
import logging
import anyio
from pathlib import Path
from app.config import get_env_settings

logger = logging.getLogger("noobackend.services.cleanup")

def _delete_stale_files():
    settings = get_env_settings()
    now = time.time()
    ttl = settings.temp_cleanup_interval_minutes * 60 # convert minutes to seconds
    
    target_dirs = [
        dir for dir in settings.temp_dir.iterdir() if dir.is_dir()
    ]
    
    for dir in target_dirs:
        if not dir.exists() or not dir.is_dir():
            continue
        
        for file_path in dir.rglob("*"):
            try:
                if not file_path.is_file():
                    continue
                last_modification_time = file_path.stat().st_mtime # modification time
                if now - last_modification_time > ttl:
                    file_path.unlink()
                    logger.info(f"Deleted stale file: {file_path}")
            except Exception as e:
                logger.exception(f"Error deleting file {file_path}: {e}")
    
async def periodic_cleanup_task():
    logger.info("Starting periodic cleanup task.")
    settings = get_env_settings()
    try:
        while True:
            await anyio.sleep(settings.temp_cleanup_interval_minutes * 60) # convert minutes to seconds
            
            await anyio.to_thread.run_sync(_delete_stale_files)
    except anyio.get_cancelled_exc_class():
        logger.error("Periodic cleanup task has been cancelled.")
        raise