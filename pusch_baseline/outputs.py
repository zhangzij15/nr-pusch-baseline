"""Transport-block statistics and SNR sweep artifacts."""

from __future__ import annotations

from collections.abc import Mapping
from contextlib import contextmanager
import csv
from io import BytesIO
import json
import math
import numbers
from operator import index
import os
from pathlib import Path
import secrets
from tempfile import gettempdir


TARGET_THROUGHPUT = "thp_at_target_mbps"


def _positive_int_or_none(value) -> int | None:
    return value if type(value) is int and value > 0 else None


def format_antenna_tag(config=None, metadata=None) -> str:
    """Return a concise Tx/Rx antenna tag such as ``'4T128R'``, or ``''`` if unavailable."""
    if isinstance(metadata, Mapping):
        recorded = metadata.get("antenna_config")
        if isinstance(recorded, str) and recorded.strip():
            return recorded.strip()

    num_tx = _positive_int_or_none(metadata.get("num_tx_ant")) if isinstance(metadata, Mapping) else None
    num_rx = _positive_int_or_none(metadata.get("num_rx_ant")) if isinstance(metadata, Mapping) else None

    if isinstance(config, Mapping):
        if num_tx is None:
            pusch = config.get("pusch")
            if isinstance(pusch, Mapping):
                num_tx = _positive_int_or_none(pusch.get("num_antenna_ports"))
        if num_rx is None:
            channel = config.get("channel")
            if isinstance(channel, Mapping):
                if channel.get("kind") == "cdl":
                    panel = channel.get("bs_panel")
                    if isinstance(panel, Mapping):
                        rows = _positive_int_or_none(panel.get("rows"))
                        cols = _positive_int_or_none(panel.get("cols"))
                        pol = panel.get("polarization", "single")
                        pol_factor = 1 if pol == "single" else 2 if pol == "dual" else None
                        if rows is not None and cols is not None and pol_factor is not None:
                            num_rx = rows * cols * pol_factor
                else:
                    num_rx = _positive_int_or_none(channel.get("num_rx_ant"))

    if num_tx is not None and num_rx is not None:
        return f"{num_tx}T{num_rx}R"
    return ""


def uniform_antenna_tag(runs) -> str:
    """Return the shared antenna tag across a mapping of runs, or ``''`` if missing/mixed."""
    if not isinstance(runs, Mapping) or not runs:
        return ""
    tags = set()
    for run in runs.values():
        if not isinstance(run, Mapping):
            return ""
        tag = format_antenna_tag(run.get("config"), run.get("metadata"))
        if not tag:
            return ""
        tags.add(tag)
    return next(iter(tags)) if len(tags) == 1 else ""


def target_throughput_report(point: dict) -> str | None:
    status = point.get("target_status")
    if status is None:
        return None
    throughput = point[_observed_throughput_field([point])]
    report = f"THP {throughput:.3f} Mbps ({status})"
    interval = point.get("throughput_ci95_mbps")
    if interval is not None:
        report += f" | 95% CI [{interval[0]:.3f}, {interval[1]:.3f}] Mbps"
    return report


def _observed_throughput_field(points):
    if all("thp_wall_clock_mbps" in point for point in points):
        return "thp_wall_clock_mbps"
    if any(point.get("ul_duty_cycle", 1.0) != 1.0 for point in points):
        return "thp_duty_cycle_mbps"
    if all("thp_including_srs_mbps" in point for point in points):
        return "thp_including_srs_mbps"
    return "thp_scheduled_mbps"


def _plot_bler_targets(axes, targets):
    for target in sorted(targets):
        axes.axhline(target, color="0.35", linestyle="--", linewidth=1.1,
                     label=f"Target BLER {100 * target:g}%")


def _plot_throughput_annotations(axes, points, field, *, color, zorder):
    intervals = [(point["snr_db"], *point["throughput_ci95_mbps"]) for point in points
                 if point.get("throughput_ci95_mbps") is not None]
    if intervals:
        snr, low, high = zip(*intervals)
        axes.vlines(snr, low, high, color=color, linewidth=1.0, alpha=0.65, zorder=zorder - 0.5)
    qualified = [(point["snr_db"], point[field]) for point in points
                 if point.get("target_status") == "at_target"]
    if qualified:
        snr, thp = zip(*qualified)
        axes.scatter(snr, thp, s=6, color=color, linewidths=0, zorder=zorder + 0.5)


def _throughput_legend(axes, points, **kwargs):
    from matplotlib.lines import Line2D

    handles, labels = axes.get_legend_handles_labels()
    if any(point.get("target_status") == "at_target" for point in points):
        handles.append(Line2D([], [], marker="o", linestyle="none", color="0.25", markersize=3))
        labels.append("BLER target met")
    elif any("target_status" in point for point in points):
        handles.append(Line2D([], [], marker="o", linestyle="none", color="0.25",
                              markerfacecolor="none", markersize=5))
        labels.append("No point met the BLER target")
    if any(point.get("throughput_ci95_mbps") is not None for point in points):
        handles.append(Line2D([], [], marker="|", linestyle="none", color="0.25", markersize=10))
        labels.append("95% SRS block-bootstrap interval")
    axes.legend(handles, labels, **kwargs)


def summarize_point(
    snr_db: float,
    num_tb: int,
    tb_errors: int,
    tb_size_bits: int,
    slot_seconds: float,
    ul_duty_cycle: float,
    stop_reason: str,
) -> dict:
    """Summarize a completed SNR point with one transport block per slot."""
    for name, raw in (("num_tb", num_tb), ("tb_errors", tb_errors), ("tb_size_bits", tb_size_bits)):
        if isinstance(raw, bool) or not isinstance(raw, numbers.Integral):
            raise ValueError(f"{name} must be an integer, not {type(raw).__name__}")
    for name, raw in (("snr_db", snr_db), ("slot_seconds", slot_seconds), ("ul_duty_cycle", ul_duty_cycle)):
        if isinstance(raw, bool) or not isinstance(raw, numbers.Real):
            raise ValueError(f"{name} must be a real number, not {type(raw).__name__}")
    try:
        snr_db = float(snr_db)
        slot_seconds = float(slot_seconds)
        ul_duty_cycle = float(ul_duty_cycle)
    except OverflowError as exc:
        raise ValueError("Numeric summary arguments must be finite") from exc
    snr_db = 0.0 if snr_db == 0.0 else snr_db
    num_tb = index(num_tb)
    tb_errors = index(tb_errors)
    tb_size_bits = index(tb_size_bits)
    if not math.isfinite(snr_db):
        raise ValueError("snr_db must be finite")
    if num_tb < 1 or not 0 <= tb_errors <= num_tb:
        raise ValueError("Expected num_tb >= 1 and 0 <= tb_errors <= num_tb")
    if tb_size_bits < 1 or not math.isfinite(slot_seconds) or slot_seconds <= 0:
        raise ValueError("Expected positive TB size and finite positive slot duration")
    if not 0.0 <= ul_duty_cycle <= 1.0:
        raise ValueError("ul_duty_cycle must be between 0 and 1")

    try:
        num_tb_f = float(num_tb)
        tb_errors_f = float(tb_errors)
        tb_size_f = float(tb_size_bits)
    except OverflowError as exc:
        raise ValueError("Numeric summary arguments must be finite") from exc
    if not (math.isfinite(num_tb_f) and math.isfinite(tb_errors_f) and math.isfinite(tb_size_f)):
        raise ValueError("Numeric summary arguments must be finite")

    bler = tb_errors_f / num_tb_f
    z = 1.959963984540054
    z_squared = z**2
    denominator = 1.0 + z_squared / num_tb_f
    center = (bler + z_squared / (2.0 * num_tb_f)) / denominator
    radius = z * math.sqrt(bler * (1.0 - bler) / num_tb_f + (z / (2.0 * num_tb_f)) ** 2)
    radius /= denominator
    zero_error_upper = -math.expm1(math.log(0.05) / num_tb_f) if tb_errors == 0 else None
    successful_tb = num_tb - tb_errors
    peak_mbps = tb_size_f / (slot_seconds * 1e6)
    if not math.isfinite(peak_mbps):
        raise ValueError("Peak throughput overflowed to a non-finite value")
    scheduled_mbps = 0.0 if successful_tb == 0 else peak_mbps * (successful_tb / num_tb)
    duty_cycle_mbps = 0.0 if (scheduled_mbps == 0.0 or ul_duty_cycle == 0.0) else scheduled_mbps * ul_duty_cycle

    return {
        "snr_db": snr_db,
        "num_tb": num_tb,
        "tb_errors": tb_errors,
        "successful_tb": successful_tb,
        "tb_size_bits": tb_size_bits,
        "slot_seconds": slot_seconds,
        "ul_duty_cycle": ul_duty_cycle,
        "bler": bler,
        "bler_wilson95_low": 0.0 if tb_errors == 0 else max(0.0, center - radius),
        "bler_wilson95_high": 1.0 if tb_errors == num_tb else min(1.0, center + radius),
        "bler_zero_error_upper95": zero_error_upper,
        "thp_scheduled_mbps": scheduled_mbps,
        "thp_duty_cycle_mbps": duty_cycle_mbps,
        "thp_peak_mbps": peak_mbps,
        "stop_reason": stop_reason,
    }


def _csv_text(value: str) -> str:
    # Variant labels may originate in imported summaries. Keep formula-like
    # text literal in spreadsheets without changing signed numeric observations.
    if value.startswith(("\t", "\r", "\n")) or value.lstrip().startswith(
        ("=", "+", "-", "@", "＝", "＋", "－", "＠")
    ):
        return "'" + value
    return value


def _format_csv_value(key: str, value):
    if isinstance(value, str):
        return _csv_text(value)
    if isinstance(value, (list, tuple, dict)):
        return json.dumps(value, allow_nan=False)
    if isinstance(value, numbers.Real) and not isinstance(value, (bool, int)):
        if not math.isfinite(value):
            raise ValueError(f"CSV field {key!r} must be finite, got {value!r}")
    elif isinstance(value, numbers.Complex) and not isinstance(value, (bool, int)):
        if not (math.isfinite(value.real) and math.isfinite(value.imag)):
            raise ValueError(f"CSV field {key!r} must be finite, got {value!r}")
    return value


def _strip_verbatim_drive(path_str: str) -> str:
    if path_str[:8].upper() == "\\\\?\\UNC\\":
        return "\\\\" + path_str[8:]
    if path_str.startswith("\\\\?\\") and len(path_str) >= 6 and path_str[5] == ":":
        return path_str[4:]
    return path_str


def _incremental_collapsed_prefixes(path: Path) -> tuple[tuple[Path, ...], Path]:
    """Return every step-by-step lexically collapsed prefix and the final collapsed path."""
    clean = Path(_strip_verbatim_drive(str(path)))
    if clean.is_absolute():
        anchor = clean.anchor
        stack: list[str] = []
        rel_parts = clean.parts[1:]
    elif os.name == "nt" and clean.root:
        base = Path(_strip_verbatim_drive(str(Path.cwd())))
        anchor = base.anchor
        stack = []
        rel_parts = clean.parts[1:]
    elif os.name == "nt" and clean.drive:
        base = Path(_strip_verbatim_drive(os.path.abspath(clean.drive)))
        anchor = base.anchor
        stack = list(base.parts[1:])
        rel_parts = clean.parts[1:]
    else:
        base = Path(_strip_verbatim_drive(str(Path.cwd())))
        anchor = base.anchor
        stack = list(base.parts[1:])
        rel_parts = clean.parts

    prefixes: list[Path] = [
        Path(anchor, *stack[:idx]) if anchor else Path(*stack[:idx])
        for idx in range(1, len(stack) + 1)
    ]
    for part in rel_parts:
        if part in ("", "."):
            continue
        if part == "..":
            if stack:
                stack.pop()
                if stack:
                    prefixes.append(Path(anchor, *stack) if anchor else Path(*stack))
        else:
            stack.append(part)
            prefixes.append(Path(anchor, *stack) if anchor else Path(*stack))
    collapsed = Path(anchor, *stack) if anchor else Path(*stack)
    return tuple(dict.fromkeys(prefixes)), collapsed


def _lexical_collapse(path: Path) -> Path:
    """Collapse '.' and '..' lexically without following symlinks or junctions."""
    _, collapsed = _incremental_collapsed_prefixes(path)
    return collapsed


def _system_link_ancestors() -> frozenset[Path]:
    """Return system-owned symlink/junction ancestors of temp/cwd roots (e.g. macOS /var)."""
    roots = (
        Path(gettempdir()),
        Path.cwd(),
        Path(_strip_verbatim_drive(str(Path(gettempdir())))),
        Path(_strip_verbatim_drive(str(Path.cwd()))),
    )
    return frozenset(
        anc for root in roots for anc in (root, *root.parents)
        if anc.is_symlink() or anc.is_junction()
    )


def _is_system_link(candidate: Path, sys_links: frozenset[Path]) -> bool:
    clean = Path(_strip_verbatim_drive(str(candidate)))
    clean_cwd = Path(_strip_verbatim_drive(str(Path.cwd())))
    return (
        candidate in sys_links
        or clean in sys_links
        or (Path.cwd() / candidate) in sys_links
        or (clean_cwd / clean) in sys_links
    )


def _probe_path_syntax(path: Path) -> None:
    try:
        os.lstat(path)
    except (FileNotFoundError, NotADirectoryError):
        pass


def check_unlinked_directory_tree(path: str | Path, label: str = "checkpoint directory") -> None:
    """Keep writes inside the requested directory tree without following symlinks or junctions."""
    raw = Path(path)
    inc_prefixes, collapsed = _incremental_collapsed_prefixes(raw)
    sys_links = _system_link_ancestors()

    def _validate_node(node: Path) -> None:
        _probe_path_syntax(node)
        if node.is_symlink() or node.is_junction():
            if not _is_system_link(node, sys_links):
                raise ValueError(f"Expected an unlinked {label}: {node}")
        elif node.exists() and not node.is_dir():
            raise ValueError(f"Path exists and is not a directory ({label}): {node}")

    if raw.is_absolute():
        current = Path(raw.anchor)
        components = raw.parts[1:]
    else:
        current = Path()
        components = raw.parts
    for part in components:
        current = current / part
        if part in ("", "."):
            continue
        _validate_node(current)
    _validate_node(raw)
    for prefix in inc_prefixes:
        _validate_node(prefix)
    _validate_node(collapsed)


def ensure_new_output_dir(output_dir: str | Path) -> Path:
    """Reject existing paths, links (including ancestor links), and non-directory ancestors before a run."""
    directory = Path(output_dir)
    inc_prefixes, collapsed = _incremental_collapsed_prefixes(directory)
    sys_links = _system_link_ancestors()
    for leaf in (directory, collapsed):
        if os.path.lexists(leaf) or leaf.is_symlink() or leaf.is_junction() or leaf.exists():
            raise FileExistsError(f"Output directory already exists: {directory}")

    def _validate_ancestor(node: Path) -> None:
        _probe_path_syntax(node)
        if node.is_symlink() or node.is_junction():
            if not node.exists():
                raise FileNotFoundError(f"Output directory parent is a broken link: {node}")
            if not node.is_dir():
                raise NotADirectoryError(f"Output directory parent is not a directory: {node}")
            if not _is_system_link(node, sys_links):
                raise ValueError(f"Expected an unlinked output directory: {node}")
        elif node.exists() and not node.is_dir():
            raise NotADirectoryError(f"Output directory parent is not a directory: {node}")

    if directory.is_absolute():
        current = Path(directory.anchor)
        parent_parts = directory.parts[1:-1]
    else:
        current = Path()
        parent_parts = directory.parts[:-1]
    for part in parent_parts:
        current = current / part
        if part in ("", "."):
            continue
        _validate_ancestor(current)
    _probe_path_syntax(directory)
    for prefix in inc_prefixes:
        _validate_ancestor(prefix)
    _probe_path_syntax(collapsed)
    if ".." in directory.parts or str(directory).startswith("\\\\?\\"):
        return collapsed
    return directory


@contextmanager
def atomic_open(path: str | Path, mode: str = "w", **kwargs):
    """Write beside ``path`` and publish the complete file with ``os.replace``.

    The staged name is unique and created exclusively. Unlike ``mkstemp``,
    which creates owner-only (0600) files, ``open`` applies the process umask,
    so published results keep the permissions of an ordinary output file.
    """
    if mode not in ("w", "wb"):
        raise ValueError("atomic_open supports only 'w' and 'wb' modes")
    target = Path(path)
    staged = target.with_name(f".{target.name}.{os.getpid()}.{secrets.token_hex(6)}.tmp")
    # A failed exclusive open does not give us ownership of the existing file.
    stream = open(staged, mode.replace("w", "x"), **kwargs)
    try:
        with stream:
            yield stream
        os.replace(staged, target)
    except BaseException:
        staged.unlink(missing_ok=True)
        raise


def write_csv(path: str | Path, rows: list[dict]) -> None:
    """Write UTF-8 CSV with literal text labels and JSON-encoded nested structures."""
    fieldnames = list(dict.fromkeys(key for row in rows for key in row))
    header = [_csv_text(str(key)) for key in fieldnames]
    if len(set(header)) != len(header):
        raise ValueError("CSV field names collide after escaping")
    with atomic_open(path, "w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(header)
        for row in rows:
            writer.writerow(_format_csv_value(key, row.get(key)) for key in fieldnames)


def write_results(
    output_dir: str | Path,
    config: dict,
    metadata: dict,
    points: list[dict],
    metric: str = "both",
) -> Path:
    """Write all tabular results and selected headless plots to a fresh directory."""
    if metric not in {"both", "bler", "thp"}:
        raise ValueError("metric must be one of both, bler, thp")
    if not isinstance(config, Mapping) or not isinstance(metadata, Mapping):
        raise ValueError("config and metadata must be mappings")
    if not isinstance(points, (list, tuple)) or not points or any(not isinstance(point, Mapping) for point in points):
        raise ValueError("At least one completed SNR point mapping is needed to write results")
    directory = ensure_new_output_dir(output_dir)

    point_rows = [dict(point) for point in points]
    summary = json.dumps(
        {"config": dict(config), "metadata": dict(metadata), "points": point_rows},
        ensure_ascii=False,
        allow_nan=False,
        indent=2,
    )
    tag = format_antenna_tag(config, metadata)
    plots = _render_plots(point_rows, metric, title=f"PUSCH ({tag})" if tag else None)
    directory.mkdir(parents=True, exist_ok=False)
    with atomic_open(directory / "summary.json", "w", encoding="utf-8") as stream:
        stream.write(summary + "\n")
    write_csv(directory / "results.csv", point_rows)
    for filename, png in plots.items():
        with atomic_open(directory / filename, "wb") as stream:
            stream.write(png)
    return directory


def _render_plots(points: list[dict], metric: str, *, title: str | None = None) -> dict[str, bytes]:
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure
    from matplotlib.ticker import PercentFormatter

    points = sorted(points, key=lambda point: point["snr_db"])
    snr_db = [point["snr_db"] for point in points]
    targets = {point["target_bler"] for point in points if point.get("target_bler") is not None}
    plots = {}
    if metric in {"both", "bler"}:
        figure = Figure(figsize=(7.2, 4.6), layout="constrained")
        canvas = FigureCanvasAgg(figure)
        ax = figure.add_subplot()
        if targets:
            ax.plot(snr_db, [point["bler"] for point in points], "o-", label="Evaluation BLER")
            _plot_bler_targets(ax, targets)
            ax.yaxis.set_major_formatter(PercentFormatter(xmax=1))
            ax.set_ylim(-0.045, 1.045)
        else:
            _plot_log_bler(ax, snr_db, points)
        if title:
            ax.set_title(title)
        ax.set(xlabel="Reference SNR (dB)", ylabel="Transport block error rate")
        ax.grid(True, which="both", alpha=0.25)
        ax.legend()
        with BytesIO() as stream:
            canvas.print_png(stream)
            plots["BLER_vs_SNR.png"] = stream.getvalue()

    if metric in {"both", "thp"}:
        figure = Figure(figsize=(7.2, 4.6), layout="constrained")
        canvas = FigureCanvasAgg(figure)
        ax = figure.add_subplot()
        if targets:
            field = _observed_throughput_field(points)
            color = "#0072B2"
            ax.plot(snr_db, [point[field] for point in points], "o-", markerfacecolor="none",
                    color=color, zorder=3, label="Measured throughput")
            _plot_throughput_annotations(ax, points, field, color=color, zorder=3)
        else:
            _plot_throughput(ax, snr_db, points)
            if any("throughput_srs_clusters" in point or point.get("throughput_ci95_mbps") is not None
                   for point in points):
                _plot_throughput_annotations(ax, points, _observed_throughput_field(points),
                                             color="#D55E00", zorder=3)
        if title:
            ax.set_title(title)
        ax.set(xlabel="Reference SNR (dB)", ylabel="Goodput (Mbit/s)", ylim=(0, None))
        if not targets and all(point["thp_scheduled_mbps"] == 0.0 for point in points):
            max_peak = max(point["thp_peak_mbps"] for point in points)
            if max_peak > 0.0:
                ax.set_ylim(0, max_peak)
        ax.grid(True, alpha=0.25)
        _throughput_legend(ax, points)
        with BytesIO() as stream:
            canvas.print_png(stream)
            plots["THP_vs_SNR.png"] = stream.getvalue()

    return plots


def _plot_log_bler(ax, snr_db, points):
    positive_bler = [point["bler"] if point["bler"] > 0 else math.nan for point in points]
    if any(point["tb_errors"] > 0 for point in points):
        ax.semilogy(snr_db, positive_bler, "o-", label="Observed BLER")
    zero_error_points = [point for point in points if point.get("bler_zero_error_upper95") is not None]
    if zero_error_points:
        ax.semilogy(
            [point["snr_db"] for point in zero_error_points],
            [point["bler_zero_error_upper95"] for point in zero_error_points],
            "v", markerfacecolor="none", color="tab:orange", label="Zero errors (95% upper bound)",
        )
    observed_zeros = [point for point in points
                      if point["tb_errors"] == 0 and point.get("bler_zero_error_upper95") is None]
    if observed_zeros:
        display_floor = min(0.01, min((p["bler"] for p in points if p["bler"] > 0), default=1.0) / 2)
        ax.semilogy(
            [p["snr_db"] for p in observed_zeros], [display_floor] * len(observed_zeros),
            "v", markerfacecolor="none", color="tab:orange", label="Zero observed errors (display floor)",
        )
    ax.set_ylim(top=1.12)


def _plot_throughput(ax, snr_db, points):
    ax.plot(snr_db, [point["thp_scheduled_mbps"] for point in points], "o-", label="PUSCH slots")
    if all("thp_wall_clock_mbps" in point for point in points):
        ax.plot(snr_db, [point["thp_wall_clock_mbps"] for point in points],
                "^-", label="All physical slots")
    elif all("thp_including_srs_mbps" in point for point in points):
        ax.plot(snr_db, [point["thp_including_srs_mbps"] for point in points],
                "^-", label="Including SRS slots")
    if (all("thp_duty_cycle_mbps" in point for point in points)
            and any(point.get("ul_duty_cycle", 1.0) != 1.0 for point in points)):
        ax.plot(snr_db, [point["thp_duty_cycle_mbps"] for point in points],
                "s--", label="UL duty-cycle adjusted")
