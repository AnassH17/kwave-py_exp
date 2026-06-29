"""Save reproducible B-mode plots with an optional ground-truth overlay."""

from pathlib import Path

import numpy as np

from .reconstruction import Reconstruction
from .scene import Scene, Target


def save_image(
    image: Reconstruction, path: Path, *, title: str, targets: tuple[Target, ...] = (),
    structure: Scene | None = None,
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
    if structure is not None:
        from matplotlib.patches import Circle

        for layer in structure.layers:
            axes.plot(image.x_m * 1e3, layer.depth_at(image.x_m) * 1e3,
                      color="#ffaf32", linewidth=1.1, linestyle="--")
        for target in structure.targets:
            axes.add_patch(Circle(
                (target.x_m * 1e3, target.z_m * 1e3), target.radius_m * 1e3,
                fill=False, edgecolor="#ffaf32", linewidth=1.1, linestyle="--",
            ))
        axes.set_xlim(image.x_m[0] * 1e3, image.x_m[-1] * 1e3)
        axes.set_ylim(image.z_m[0] * 1e3, image.z_m[-1] * 1e3)
    elif targets:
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


def save_material_maps(scene: Scene, path: Path) -> tuple[float, float]:
    """Save both acoustic property arrays and a plot of the imaged region."""
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure

    x, z = scene.grid_axes()
    speed, density = scene.material_maps(x, z)
    np.savez_compressed(path / "materials.npz", x_m=x, z_m=z,
                        sound_speed_m_s=speed, density_kg_m3=density)
    figure = Figure(figsize=(9, 4), layout="constrained")
    FigureCanvasAgg(figure)
    for index, (values, label) in enumerate(
        ((speed, "Sound speed (m/s)"), (density, "Density (kg/m³)")), start=1,
    ):
        axes = figure.add_subplot(1, 2, index)
        grid = axes.pcolormesh(x * 1e3, z * 1e3, values.T, shading="nearest", cmap="viridis")
        axes.set(
            xlabel="Lateral position (mm)", ylabel="Depth (mm)", aspect="equal",
            xlim=(-8, 8), ylim=(19, 6),
        )
        figure.colorbar(grid, ax=axes, label=label)
    figure.savefig(path / "materials.png", dpi=150)
    return float(speed.min()), float(speed.max())
