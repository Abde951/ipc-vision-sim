import random
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Iterator

from PIL import Image, ImageEnhance


@dataclass
class FrameEvent:
    piece_id: int
    trigger_ts: float
    source_name: str
    image_path: Path
    image: Image.Image


class ConveyorLineSimulator:
    """Simulates a conveyor belt with a photoelectric trigger and slight lighting jitter."""

    def __init__(
        self,
        image_paths: list[Path],
        pieces_per_sec: float = 1.0,
        jitter_brightness: float = 0.05,
        seed: int = 42,
    ) -> None:
        if not image_paths:
            raise ValueError("image_paths must contain at least one image")
        self.image_paths = image_paths
        self.pieces_per_sec = max(0.1, pieces_per_sec)
        self.jitter_brightness = jitter_brightness
        self.rng = random.Random(seed)
        self._piece_id = 0

    def stream(
        self, max_pieces: int | None = None,
        on_trigger: Callable[[int, Path, float], None] | None = None,
    ) -> Iterator[FrameEvent]:
        """Yields FrameEvent objects at roughly `pieces_per_sec` cadence."""
        interval = 1.0 / self.pieces_per_sec
        next_tick = time.perf_counter()

        while max_pieces is None or self._piece_id < max_pieces:
            now = time.perf_counter()
            if now < next_tick:
                time.sleep(next_tick - now)

            trigger_ts = time.perf_counter()
            self._piece_id += 1
            path = self.rng.choice(self.image_paths)
            factor = 1.0
            if self.jitter_brightness > 0:
                factor += self.rng.uniform(-self.jitter_brightness, self.jitter_brightness)
            if on_trigger is not None:
                on_trigger(self._piece_id, path, factor)
            with Image.open(path) as source:
                img = source.convert("RGB")
            if factor != 1.0:
                img = ImageEnhance.Brightness(img).enhance(factor)

            yield FrameEvent(
                piece_id=self._piece_id,
                trigger_ts=trigger_ts,
                source_name=path.name,
                image_path=path,
                image=img,
            )

            # Advance schedule from target tick to avoid drift; catch up cleanly if paused
            next_tick = max(next_tick + interval, time.perf_counter())
