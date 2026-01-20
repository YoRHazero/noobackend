"""
Background preloader service for counterpart cache.

This module provides a service that preemptively computes counterpart results
for upcoming group_ids in the background, storing them in cache to improve
response times for subsequent requests.
"""

import asyncio
import logging
import time
from dataclasses import dataclass
from functools import partial
from typing import Optional

from cachetools import LRUCache
from jwstnoobfriend.navigation import FileBox

from app.config import EnvironmentSettings

logger = logging.getLogger("noobackend.preloader")


@dataclass
class PreloadTask:
    """Represents a preload task for a specific group_id."""

    group_id: int
    ref_basename: str


class PreloaderService:
    """
    Service that manages background preloading of counterpart results.

    This service maintains a queue of preload tasks and processes them
    in the background without blocking the main request/response cycle.
    """

    def __init__(
        self,
        clear_box: FileBox,
        grism_box: FileBox,
        box_group: dict[int, FileBox],
        counterpart_cache: LRUCache,
        settings: EnvironmentSettings,
    ):
        self.clear_box = clear_box
        self.grism_box = grism_box
        self.box_group = box_group
        self.counterpart_cache = counterpart_cache
        self.settings = settings

        # Task queue and tracking
        self.task_queue: asyncio.Queue[PreloadTask] = asyncio.Queue()
        self.pending_tasks: set[int] = set()  # Track group_ids being processed
        self.task_lock = asyncio.Lock()  # Protect pending_tasks set

        # Control flags
        self.running = False
        self.worker_task: Optional[asyncio.Task] = None

    async def start(self):
        """Start the background worker task."""
        if self.running:
            logger.warning("Preloader service is already running")
            return

        self.running = True
        self.worker_task = asyncio.create_task(self._worker())
        logger.info("Preloader service started")

    async def stop(self):
        """Stop the background worker task gracefully."""
        if not self.running:
            return

        self.running = False

        # Wait for worker to finish current task
        if self.worker_task:
            await self.worker_task

        logger.info("Preloader service stopped")

    async def schedule_preload(self, group_id: int, num_ahead: int = 2):
        """
        Schedule preload tasks for the next num_ahead group_ids.

        Args:
            group_id: The current group_id being requested
            num_ahead: Number of subsequent group_ids to preload (default: 2)
        """
        preload_group_ids = []

        for offset in range(1, num_ahead + 1):
            next_group_id = group_id + offset

            # Check if group_id exists
            if next_group_id not in self.box_group:
                logger.debug(f"Group ID {next_group_id} does not exist, skipping")
                continue

            # Get ref_basename for this group_id
            group_box = self.box_group[next_group_id]
            ref_info = group_box[0]
            ref_basename = ref_info.basename

            # Check if already cached
            if ref_basename in self.counterpart_cache:
                logger.debug(
                    f"Group ID {next_group_id} (basename: {ref_basename}) "
                    f"already cached, skipping"
                )
                continue

            # Check if already pending
            async with self.task_lock:
                if next_group_id in self.pending_tasks:
                    logger.debug(f"Group ID {next_group_id} already pending, skipping")
                    continue

                # Mark as pending
                self.pending_tasks.add(next_group_id)

            # Create and queue task
            task = PreloadTask(group_id=next_group_id, ref_basename=ref_basename)
            await self.task_queue.put(task)
            preload_group_ids.append(next_group_id)

        if preload_group_ids:
            logger.info(
                f"Scheduled preload for group_ids: {preload_group_ids} "
                f"(triggered by group_id={group_id})"
            )

    async def _worker(self):
        """Background worker that processes preload tasks from the queue."""
        logger.info("Preloader worker started")

        while self.running:
            try:
                # Wait for task with timeout to check running flag periodically
                task = await asyncio.wait_for(self.task_queue.get(), timeout=1.0)
            except asyncio.TimeoutError:
                continue

            try:
                await self._preload_counterpart(task)
            except Exception as e:
                logger.exception(f"Error preloading group_id {task.group_id}: {e}")
            finally:
                # Remove from pending tasks
                async with self.task_lock:
                    self.pending_tasks.discard(task.group_id)

                self.task_queue.task_done()

        logger.info("Preloader worker stopped")

    async def _preload_counterpart(self, task: PreloadTask):
        """
        Execute the actual preload computation for a counterpart result.

        Args:
            task: The PreloadTask to execute
        """
        start_time = time.time()
        logger.info(
            f"Starting preload for group_id {task.group_id} "
            f"(basename: {task.ref_basename})"
        )

        # Double-check cache (in case it was added while waiting in queue)
        if task.ref_basename in self.counterpart_cache:
            logger.info(f"Group ID {task.group_id} was cached while waiting, skipping")
            return

        # Get grism info
        grism_info = self.grism_box[task.ref_basename]

        # Compute counterpart in thread pool (CPU-intensive operation)
        loop = asyncio.get_event_loop()
        counterpart_result = await loop.run_in_executor(
            None,
            partial(
                self.clear_box.counterpart,
                grism_info=grism_info,
                stage_grism=self.settings.grism_products_stage,
                stage_image=self.settings.clear_products_stage,
            ),
        )

        # Store in cache
        self.counterpart_cache[task.ref_basename] = counterpart_result

        elapsed = time.time() - start_time
        logger.info(
            f"Completed preload for group_id {task.group_id} "
            f"(basename: {task.ref_basename}) in {elapsed:.2f}s"
        )
