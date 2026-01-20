import time
import logging
import anyio
from pathlib import Path
from datetime import datetime, timezone, timedelta
from sqlmodel import Session, select
from app.config import get_env_settings
from app.database import get_cache_engine
from app.models.fitjob import FitJob

logger = logging.getLogger("noobackend.services.cleanup")


def _cleanup_expired_entries_under_dir(
    root_dir: Path,
    ttl_seconds: float,
    *,
    now_epoch_seconds: float | None = None,
) -> None:
    if now_epoch_seconds is None:
        now_epoch_seconds = time.time()

    all_entries_deepest_first = sorted(
        root_dir.rglob("*"),
        key=lambda entry_path: len(entry_path.parts),
        reverse=True,
    )

    for entry_path in all_entries_deepest_first:
        try:
            entry_stat = entry_path.lstat()
        except FileNotFoundError:
            continue

        try:
            # Handle directories
            if entry_path.is_dir() and not entry_path.is_symlink():
                # Try to remove empty directories
                try:
                    entry_path.rmdir()
                    logger.info("Deleted empty directory: %s", entry_path)
                except OSError:
                    # Directory not empty or other error, skip
                    pass
            else:
                # Handle files and symlinks
                entry_mtime_epoch_seconds = entry_stat.st_mtime
                is_expired = (
                    now_epoch_seconds - entry_mtime_epoch_seconds
                ) > ttl_seconds

                if is_expired:
                    entry_path.unlink(missing_ok=True)
                    logger.info("Deleted stale file/link: %s", entry_path)
        except Exception:
            logger.exception("Error cleaning path: %s", entry_path)


def _delete_stale_files():
    settings = get_env_settings()

    ttl_seconds = settings.temp_cleanup_interval_minutes * 60
    now_epoch_seconds = time.time()

    for child_dir in settings.temp_dir.iterdir():
        if not child_dir.is_dir():
            continue

        _cleanup_expired_entries_under_dir(
            root_dir=child_dir,
            ttl_seconds=ttl_seconds,
            now_epoch_seconds=now_epoch_seconds,
        )


def _delete_stale_cache_entries():
    """Delete expired entries from cache.db (FitJob table)."""
    settings = get_env_settings()
    now = datetime.now(timezone.utc)
    ttl_minutes = settings.temp_cleanup_interval_minutes
    expiration_time = now - timedelta(minutes=ttl_minutes)

    try:
        engine = get_cache_engine()
        with Session(engine) as session:
            # Find all expired FitJob entries
            statement = select(FitJob).where(FitJob.created_at < expiration_time)
            expired_jobs = session.exec(statement).all()

            deleted_count = 0
            for job in expired_jobs:
                session.delete(job)
                deleted_count += 1

            session.commit()

            if deleted_count > 0:
                logger.info(f"Deleted {deleted_count} expired entries from cache.db")
    except Exception as e:
        logger.exception(f"Error deleting expired cache entries: {e}")


async def periodic_cleanup_task():
    logger.info("Starting periodic cleanup task.")
    settings = get_env_settings()
    try:
        while True:
            await anyio.sleep(
                settings.temp_cleanup_interval_minutes * 60
            )  # convert minutes to seconds

            await anyio.to_thread.run_sync(_delete_stale_files)
            await anyio.to_thread.run_sync(_delete_stale_cache_entries)
    except anyio.get_cancelled_exc_class():
        logger.error("Periodic cleanup task has been cancelled.")
        raise
