"""Общий запуск Isaac Sim и запись камеры для собственных учебных роботов.

В этом модуле нет геометрии руки или контроллера. Он изолирует технические
настройки Kit, чтобы файлы механики и управления можно было читать отдельно.
"""

import os
import sys
from pathlib import Path


def launch(headless, output_dir):
    from isaacsim import SimulationApp

    extra = ["--/app/file/ignoreUnsavedOnExit=true"]
    if os.name == "nt":
        extra += ["--/app/vulkan=false", "--/app/d3d12=true"]
        font = Path(os.environ.get("WINDIR", "C:/Windows")) / "Fonts/segoeui.ttf"
        if not headless and font.is_file():
            output_dir.mkdir(parents=True, exist_ok=True)
            glyphs = output_dir / "ui_glyphs.txt"
            glyphs.write_text(
                "".join(map(chr, range(32, 127)))
                + "".join(map(chr, range(0x400, 0x530)))
                + "°…·→×−—–",
                encoding="utf-8",
            )
            extra += [
                f"--/app/font/customFontPath={font.as_posix()}",
                f"--/app/font/customRegionFiles=[{glyphs.resolve().as_posix()}]",
            ]
    sys.argv = [sys.argv[0]]
    return SimulationApp(
        {
            "headless": headless,
            "width": 1280,
            "height": 800,
            "window_width": 1440,
            "window_height": 900,
            "multi_gpu": False,
            "renderer": "RaytracedLighting",
            "anti_aliasing": 2,
            "extra_args": extra,
            "enable_crashreporter": False,
            "fast_shutdown": True,
        }
    )


def yaw_and_tilt(quaternion):
    """Из wxyz получаем поворот вокруг Z и наклон верхней оси объекта."""
    import math

    w, x, y, z = quaternion
    yaw = math.atan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))
    tilt = math.acos(max(-1, min(1, 1 - 2 * (x * x + y * y))))
    return yaw, tilt


class CameraRecorder:
    def __init__(self, world, output_dir, control_dt, frames=1200, poster_step=300):
        import imageio.v2 as imageio
        import omni.replicator.core as rep
        from omni.kit.viewport.utility import get_active_viewport

        self.directory = output_dir
        self.frames = frames
        self.poster_step = poster_step
        self.closed = False
        self.product = rep.create.render_product(
            str(get_active_viewport().camera_path), (1280, 800)
        )
        self.rgb = rep.AnnotatorRegistry.get_annotator("rgb", device="cpu")
        self.rgb.attach([self.product])
        self.writer = imageio.get_writer(
            str(output_dir / "preview.mp4"),
            fps=round(1 / control_dt),
            codec="libx264",
            quality=8,
        )
        # Только рендер: прогрев камеры не меняет модельное физическое время.
        for _ in range(10):
            world.render()

    def capture(self, step):
        import imageio.v2 as imageio
        import numpy as np

        if self.closed:
            return
        frame = np.asarray(self.rgb.get_data())
        if frame.ndim == 3 and frame.size:
            frame = frame[:, :, :3]
            self.writer.append_data(frame)
            if step == self.poster_step:
                imageio.imwrite(self.directory / "preview.png", frame)
        if step >= self.frames:
            self.close()

    def close(self):
        if not self.closed:
            self.writer.close()
            self.rgb.detach()
            self.closed = True
