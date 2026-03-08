"""Save reproducible B-mode plots with an optional ground-truth overlay."""

from pathlib import Path

import numpy as np

from .reconstruction import Reconstruction
from .scene import Target


def save_image(
    image: Reconstruction, path: Path, *, title: str, targets: tuple[Target, ...] = (),
) -> None:
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure

    peak = float(image.envelope.max())
    if not np.isfinite(peak) or peak <= 0:
        raise ValueError("Cannot plot an image without a positive finite peak.")
    relative_db = 20 * np.log10(np.maximum(image.envelope / peak, 1e-3))

    figure = Figure(figsize=(7, 5), layout="constrained")
    FigureCanvasAgg(figure)
    axes = figure.add_subplot()
    rendered = axes.pcolormesh(
        image.x_m * 1e3, image.z_m * 1e3, relative_db,
        shading="nearest", cmap="gray", vmin=-55, vmax=0,
    )
    if targets:
        axes.scatter(
            [target.x_m * 1e3 for target in targets],
            [target.z_m * 1e3 for target in targets],
            s=55, facecolors="none", edgecolors="#ffaf32", label="True target center",
        )
        axes.legend(loc="upper right")
    axes.set(title=title, xlabel="Lateral position (mm)", ylabel="Depth (mm)", aspect="equal")
    axes.invert_yaxis()
    figure.colorbar(rendered, ax=axes, label="Envelope relative to peak (dB)")
    path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(path, dpi=150)
