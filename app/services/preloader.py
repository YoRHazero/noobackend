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
from jwstnoobfriend.extraction import NoobCutout
from jwstnoobfriend.extraction.detector import (
    create_emission_mask,
    filter_dilated_mask,
    subtract_continuum,
)
from jwstnoobfriend.navigation import FileBox
import numpy as np

from app.config import EnvironmentSettings

logger = logging.getLogger("noobackend.preloader")


@dataclass
class PreloadTask:
    """Represents a preload task for a specific group_id."""

    group_id: int
    ref_basename: str
    task_type: str = "counterpart"  # "counterpart" or "emission_mask"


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
        emission_mask_cache: LRUCache,
        settings: EnvironmentSettings,
    ):
        self.clear_box = clear_box
        self.grism_box = grism_box
        self.box_group = box_group
        self.counterpart_cache = counterpart_cache
        self.emission_mask_cache = emission_mask_cache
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

            # Schedule counterpart preload if not cached
            if ref_basename not in self.counterpart_cache:
                async with self.task_lock:
                    pending_key = (next_group_id, "counterpart")
                    if pending_key not in self.pending_tasks:
                        self.pending_tasks.add(pending_key)
                        task = PreloadTask(
                            group_id=next_group_id,
                            ref_basename=ref_basename,
                            task_type="counterpart",
                        )
                        await self.task_queue.put(task)
                        preload_group_ids.append(next_group_id)

            # Schedule emission mask preload if not cached
            if next_group_id not in self.emission_mask_cache:
                async with self.task_lock:
                    pending_key = (next_group_id, "emission_mask")
                    if pending_key not in self.pending_tasks:
                        self.pending_tasks.add(pending_key)
                        task = PreloadTask(
                            group_id=next_group_id,
                            ref_basename=ref_basename,
                            task_type="emission_mask",
                        )
                        await self.task_queue.put(task)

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
                if task.task_type == "counterpart":
                    await self._preload_counterpart(task)
                elif task.task_type == "emission_mask":
                    await self._preload_emission_mask(task)
            except Exception as e:
                logger.exception(
                    f"Error preloading {task.task_type} for group_id {task.group_id}: {e}"
                )
            finally:
                # Remove from pending tasks
                async with self.task_lock:
                    self.pending_tasks.discard((task.group_id, task.task_type))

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

    async def _preload_emission_mask(self, task: PreloadTask):
        """
        Compute and cache the emission mask for a group.

        The mask is computed by:
        1. Creating a reference cutout based on the first image in the group
        2. For each image in the group, computing the emission mask
        3. Reprojecting and stacking all masks
        4. Storing the result as uint8 array with boundary coordinates
        """
        start_time = time.time()
        logger.info(f"Starting emission mask preload for group_id {task.group_id}")

        # Double-check cache
        if task.group_id in self.emission_mask_cache:
            logger.info(
                f"Emission mask for group_id {task.group_id} was cached while waiting, skipping"
            )
            return

        group_box = self.box_group[task.group_id]
        grism_stage = self.settings.grism_products_stage

        # Get reference info for cutout
        ref_info = group_box[0]
        ref_cover = ref_info[grism_stage]

        # Create reference cutout with padding
        ref_cutout = NoobCutout(
            target_wcs=ref_cover.wcs,
            x_bounds=(-100, ref_cover.data.shape[1] + 100),
            y_bounds=(-100, ref_cover.data.shape[0] + 100),
        )

        # Compute emission mask in thread pool
        loop = asyncio.get_event_loop()
        result = await loop.run_in_executor(
            None,
            partial(
                self._compute_emission_mask,
                group_box=group_box,
                ref_cutout=ref_cutout,
                grism_stage=grism_stage,
            ),
        )

        # Store in cache with boundary info
        self.emission_mask_cache[task.group_id] = result

        elapsed = time.time() - start_time
        logger.info(
            f"Completed emission mask preload for group_id {task.group_id} in {elapsed:.2f}s"
        )

    def _compute_emission_mask(
        self,
        group_box: FileBox,
        ref_cutout: NoobCutout,
        grism_stage: str,
    ) -> dict:
        """Compute emission mask (CPU-intensive, runs in thread pool)."""
        x_size = ref_cutout.x_bounds[1] - ref_cutout.x_bounds[0]
        y_size = ref_cutout.y_bounds[1] - ref_cutout.y_bounds[0]

        # Determine dtype based on number of frames
        num_frames = len(group_box)
        if num_frames <= 8:
            dtype = np.uint8
            dtype_str = "uint8"
        elif num_frames <= 16:
            dtype = np.uint16
            dtype_str = "uint16"
        elif num_frames <= 32:
            dtype = np.uint32
            dtype_str = "uint32"
        else:
            dtype = np.uint32
            dtype_str = "uint32"

        mask_array = np.zeros((y_size, x_size), dtype=dtype)

        for i, grism_info in enumerate(group_box.info_list):
            if i >= 32:
                break  # Limit to 32 frames for bitmask safety

            cover = grism_info[grism_stage]
            emission_only, _ = subtract_continuum(
                cover.data, lam=1.0e4, p=0.05, pupil="GRISMR"
            )
            # Use method="reproject" to avoid shape mismatch
            emission_only_reprojected = ref_cutout.get_cutout(
                emission_only, wcs=cover.wcs, extract_type="GRISM", method="reproject"
            )
            emission_mask = create_emission_mask(emission_only_reprojected)
            final_mask = filter_dilated_mask(emission_mask)

            # Add bit for this frame
            bit_val = dtype(1 << i)
            mask_array |= (final_mask > 0).astype(dtype) * bit_val

        return {
            "mask": mask_array,
            "x_start": ref_cutout.x_bounds[0],
            "x_end": ref_cutout.x_bounds[1],
            "y_start": ref_cutout.y_bounds[0],
            "y_end": ref_cutout.y_bounds[1],
            "num_frames": num_frames,
            "dtype_str": dtype_str,
        }
