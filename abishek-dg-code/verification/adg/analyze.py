"""Analyze saved ADG-paper baseline runs without advancing the solver."""
from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path

from common import mechanism_species, text_values

PAPER = json.loads((Path(__file__).with_name("paper_reference.json")).read_text())


def table(path: Path) -> dict:
    import numpy as np
    with path.open(newline="") as stream:
        reader = csv.DictReader(stream)
        names = reader.fieldnames
        rows = list(reader)
    if not names or not rows:
        raise ValueError(f"empty CSV: {path}")
    return {name: np.array([float(row[name]) if row[name].strip() else float("nan")
                           for row in rows]) for name in names}


def snapshots(directory: Path) -> list[tuple[float, Path]]:
    with (directory / "snapshots.csv").open(newline="") as stream:
        rows = [(float(row["time_s"]), directory / row["file"])
                for row in csv.DictReader(stream) if row["file"] != "profile_9999.csv"]
    return sorted(rows)


def line_fit(t, x) -> dict:
    import numpy as np
    centered_t, centered_x = t - np.mean(t), x - np.mean(x)
    denominator = float(np.dot(centered_t, centered_t))
    if denominator <= 0:
        raise ValueError("insufficient time span for wave-speed fit")
    speed = float(np.dot(centered_t, centered_x) / denominator)
    predicted = np.mean(x) + speed * centered_t
    residual = x - predicted
    total = float(np.dot(centered_x, centered_x))
    r_squared = 1 - float(np.dot(residual, residual)) / total if total > 0 else 0.0
    standard_error = math.sqrt(float(np.dot(residual, residual)) /
                               max(1, len(t) - 2) / denominator)
    return {"speed_m_per_s": speed, "speed_standard_error_m_per_s": standard_error,
            "r_squared": r_squared, "samples": len(t),
            "travel_m": float(np.max(x) - np.min(x)),
            "time_interval_s": [float(t[0]), float(t[-1])]}


def percentage(value: float, reference: float) -> float:
    return 100 * (value - reference) / reference


def analyze(directory: Path, fit_left=0.04, fit_right=0.15,
            auto_reference: Path | None = None, plots=True) -> dict:
    import numpy as np
    report = {"directory": str(directory), "numerical_health": "FAIL",
              "paper_agreement": "NOT_ESTABLISHED_MODEL_VARIANT",
              "measurement_status": "UNAVAILABLE", "errors": [], "warnings": [],
              "model_differences": PAPER["current_model_differences"]}
    try:
        config = text_values(directory / "config.txt")
        summary = text_values(directory / "summary.txt")
        history = table(directory / "history.csv")
        report["case"] = config["case"]
        report["config"] = config
        report["summary"] = summary
        requested_time = float(config["final_time_s"])
        if summary.get("completed") != "1":
            report["errors"].append("Solver did not complete: " + summary.get("message", "unknown"))
        if abs(history["time_s"][-1] - requested_time) > max(1e-15, requested_time * 1e-10):
            report["errors"].append("Final history time does not equal requested final time")
        if np.any(np.diff(history["time_s"]) < 0):
            report["errors"].append("History times are not monotone")
        required = ("mass_kg_per_m2", "energy_J_per_m2", "T_min_K", "T_max_K",
                    "p_min_Pa", "rho_min", "Y_min", "Y_sum_error")
        for key in required:
            if not np.all(np.isfinite(history[key])):
                report["errors"].append(f"Nonfinite history field: {key}")
        species = mechanism_species(Path(config["mechanism"]))
        lower, upper = max(s["low"] for s in species), min(s["high"] for s in species)
        if (np.any(history["T_min_K"] < lower - 1e-7)
                or np.any(history["T_max_K"] > upper + 1e-7)
                or np.any(history["p_min_Pa"] <= 0)
                or np.any(history["rho_min"] <= 0)
                or np.any(history["Y_min"] < -1e-10)
                or np.any(history["Y_sum_error"] > 1e-9)):
            report["errors"].append("History contains an inadmissible primitive/species state")
        saved = snapshots(directory)
        if not saved:
            raise ValueError("no usable profile snapshots")
        profile = table(saved[-1][1])
        if not np.allclose(profile["time_s"], requested_time, rtol=1e-10, atol=1e-15):
            report["errors"].append("Final profile time does not equal requested final time")
        for key, values in profile.items():
            if not np.all(np.isfinite(values)):
                report["errors"].append(f"Nonfinite final profile field: {key}")
        if (np.any(profile["rho_kg_per_m3"] <= 0) or np.any(profile["p_Pa"] <= 0)
                or np.any(profile["T_K"] < lower - 1e-7)
                or np.any(profile["T_K"] > upper + 1e-7)):
            report["errors"].append("Final profile primitive admissibility failure")
        species_fields = ["Y_" + s["name"] for s in species]
        if (np.max(np.abs(sum(profile[k] for k in species_fields) - 1)) > 1e-9
                or min(float(np.min(profile[k])) for k in species_fields) < -1e-10):
            report["errors"].append("Final profile species closure/admissibility failure")
        report["observations"] = {
            "max_temperature_K": float(history["T_max_K"][-1]),
            "max_pressure_Pa": float(history["p_max_Pa"][-1]),
            "retries": int(history["retries"][-1]),
            "steps": int(history["step"][-1]),
            "wall_seconds": float(history["wall_seconds"][-1]),
            "initial_mass_kg_per_m2": float(history["mass_kg_per_m2"][0]),
            "final_mass_kg_per_m2": float(history["mass_kg_per_m2"][-1]),
            "initial_energy_J_per_m2": float(history["energy_J_per_m2"][0]),
            "final_energy_J_per_m2": float(history["energy_J_per_m2"][-1])}
        if config["case"] == "autoignition":
            if summary.get("periodic_conservation") != "PASS":
                report["errors"].append("Periodic inventory conservation failed")
            ignition = np.flatnonzero(history["T_max_K"] >= 1500)
            ignition_time = None
            if len(ignition):
                i = int(ignition[0])
                ignition_time = float(history["time_s"][i])
                if i > 0 and history["T_max_K"][i] != history["T_max_K"][i-1]:
                    fraction = ((1500 - history["T_max_K"][i-1]) /
                                (history["T_max_K"][i] - history["T_max_K"][i-1]))
                    ignition_time = float(history["time_s"][i-1] + fraction *
                                          (history["time_s"][i] - history["time_s"][i-1]))
            report["autoignition"] = {
                "ignition_time_Tmax_1500K_s": ignition_time,
                "fuel_consumed_fraction": float(1 - history["H2_mass_kg_per_m2"][-1] /
                                                history["H2_mass_kg_per_m2"][0]),
                "left_1500K_front_m": finite_or_none(history["left_front_m"][-1]),
                "right_1500K_front_m": finite_or_none(history["right_front_m"][-1]),
                "symmetry_T_rms_K": float(history["symmetry_T_rms_K"][-1]),
                "symmetry_u_rms_m_per_s": float(history["symmetry_u_rms_m_per_s"][-1]),
                "final_HO2_max_mass_fraction": float(np.max(profile["Y_HO2"])),
                "profile_reference_status": "NO_TABULATED_PAPER_PROFILE"}
            report["measurement_status"] = "IGNITION_OBSERVED" if ignition_time is not None else "IGNITION_NOT_OBSERVED"
            if abs(requested_time - PAPER["autoignition"]["snapshot_time_s"]) > 1e-12:
                report["warnings"].append("Run does not reach the paper's Figure 4 snapshot time")
            if auto_reference:
                report["autoignition"]["digitized_profile_errors"] = compare_reference(
                    profile, auto_reference, saved[-1][0])
                report["autoignition"]["profile_reference_status"] = "DIGITIZED_MODEL_VARIANT_COMPARISON"
        else:
            position = history["shock_position_m"]
            mask = (np.isfinite(position) & (position >= fit_left) & (position <= fit_right)
                    & (history["time_s"] > 0)
                    & np.isfinite(history["near_shock_p_Pa"])
                    & np.isfinite(history["T_at_near_shock_p_K"]))
            t, x = history["time_s"][mask], position[mask]
            h = float(config["length_m"]) / int(config["cells"])
            det = {"fit_window_m": [fit_left, fit_right],
                   "pressure_estimator": "maximum within 8 cells behind detected leading pressure front",
                   "temperature_estimator": "temperature at that sampled pressure maximum",
                   "paper_targets": PAPER["detonation"]["SA"]}
            report["detonation"] = det
            if len(t) >= 5 and np.ptp(x) >= max(10 * h, 0.01):
                fit = line_fit(t, x)
                det.update(fit)
                pressure = history["near_shock_p_Pa"][mask]
                temperature = history["T_at_near_shock_p_K"][mask]
                det["vn_pressure_Pa"] = float(np.mean(pressure))
                det["vn_pressure_std_Pa"] = float(np.std(pressure))
                det["vn_temperature_K"] = float(np.mean(temperature))
                det["vn_temperature_std_K"] = float(np.std(temperature))
                det["paper_signed_error_percent"] = {
                    key: percentage(det[key], reference)
                    for key, reference in PAPER["detonation"]["SA"].items()}
                model = text_values(directory / "current_model_reference.txt")
                det["current_model_reference"] = model
                det["current_model_signed_error_percent"] = {
                    "speed_m_per_s": percentage(det["speed_m_per_s"], float(model["cj_speed_m_per_s"])),
                    "vn_pressure_Pa": percentage(det["vn_pressure_Pa"], float(model["vn_pressure_Pa"])),
                    "vn_temperature_K": percentage(det["vn_temperature_K"], float(model["vn_temperature_K"]))}
                if len(t) >= 10:
                    middle = len(t) // 2
                    first, second = line_fit(t[:middle], x[:middle]), line_fit(t[middle:], x[middle:])
                    det["early_speed_m_per_s"] = first["speed_m_per_s"]
                    det["late_speed_m_per_s"] = second["speed_m_per_s"]
                    det["segment_speed_difference_percent"] = 100 * abs(
                        first["speed_m_per_s"] - second["speed_m_per_s"]) / max(abs(fit["speed_m_per_s"]), 1e-30)
                reliable = (fit["speed_m_per_s"] > 0 and fit["r_squared"] >= 0.98
                            and np.min(np.diff(x)) >= -h
                            and det.get("segment_speed_difference_percent", 0) <= 5)
                report["measurement_status"] = "PROPAGATION_MEASURED" if reliable else "TRANSIENT_OR_POOR_FIT"
                if not reliable:
                    report["warnings"].append("Detonation-speed measurement is not demonstrably steady")
                if np.max(pressure) / max(np.min(pressure), 1e-30) > 1.2:
                    report["warnings"].append("Near-shock pressure varies by more than 20% in the fit window")
            else:
                report["measurement_status"] = "INSUFFICIENT_FRONT_TRAVEL"
                report["warnings"].append("No mature detonation measurement: require >=5 samples and >=10 cells / 10 mm travel")
            report["warnings"].append("Open-domain mass/energy changes are inventories, not conservation errors")
        report["numerical_health"] = "PASS" if not report["errors"] else "FAIL"
        if plots:
            try:
                plot(directory, config, history, saved, report, auto_reference)
            except Exception as error:
                report["warnings"].append("Plot generation failed: " + str(error))
    except Exception as error:
        report["errors"].append(str(error))
        report["numerical_health"] = "FAIL"
    # Strict JSON: represent absent front positions by null, not nonstandard NaN.
    report = clean_json(report)
    (directory / "analysis.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    return report


def finite_or_none(value):
    return float(value) if math.isfinite(value) else None


def clean_json(value):
    if isinstance(value, dict):
        return {k: clean_json(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [clean_json(v) for v in value]
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value


def compare_reference(profile, reference_file: Path, time: float) -> dict:
    import numpy as np
    if abs(time - PAPER["autoignition"]["snapshot_time_s"]) > 1e-12:
        raise ValueError("digitized Figure 4 comparison requires t=1.4e-4 s")
    reference = table(reference_file)
    x = reference["x_m"]
    if not np.all(np.isfinite(x)) or np.any(np.diff(x) <= 0):
        raise ValueError("digitized x_m must be finite and strictly increasing, in meters")
    if "time_s" in reference and not np.allclose(reference["time_s"], time, atol=1e-12, rtol=0):
        raise ValueError("digitized reference times differ from the snapshot")
    result = {}
    for key, values in reference.items():
        if key not in profile or key in ("x_m", "time_s"):
            continue
        valid = (np.isfinite(values) & (x >= profile["x_m"][0]) & (x <= profile["x_m"][-1]))
        if not np.any(valid):
            continue
        difference = np.interp(x[valid], profile["x_m"], profile[key]) - values[valid]
        result[key] = {"rms": float(np.sqrt(np.mean(difference ** 2))),
                       "max_absolute": float(np.max(np.abs(difference))),
                       "points": int(np.sum(valid))}
    if not result:
        raise ValueError("digitized CSV has no comparable finite profile values")
    return result


def plot(directory, config, history, saved, report, auto_reference):
    import numpy as np
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    profiles = [(time, table(path)) for time, path in saved]
    final = profiles[-1][1]
    if config["case"] == "autoignition":
        fields = [("u_m_per_s", "u [m/s]", 1), ("p_Pa", "p [kPa]", 1e-3),
                  ("T_K", "T [K]", 1), ("qdot_W_per_m3", "Heat release [W/m³]", 1),
                  ("Y_H2", "H₂ mass fraction", 1), ("Y_HO2", "HO₂ mass fraction", 1)]
        reference = table(auto_reference) if auto_reference else {}
        fig, axes = plt.subplots(3, 2, figsize=(11, 10), constrained_layout=True)
        for axis, (key, label, factor) in zip(axes.flat, fields):
            axis.plot(final["x_m"] * 1000, final[key] * factor, label="Current solver")
            if key == "T_K":
                axis.plot(profiles[0][1]["x_m"] * 1000, profiles[0][1][key], "--", label="Initial")
            if key in reference:
                axis.plot(reference["x_m"] * 1000, reference[key] * factor, ".", label="Digitized paper SA")
            axis.set(xlabel="x [mm]", ylabel=label); axis.grid(alpha=0.25); axis.legend()
        fig.suptitle(f"Autoignition, t={profiles[-1][0]:.6g} s — current-model variant")
        fig.savefig(directory / "autoignition_profiles.png", dpi=170); plt.close(fig)
        fig, axes = plt.subplots(1, 3, figsize=(14, 4), constrained_layout=True)
        for axis, key in zip(axes, ("T_K", "p_Pa", "Y_HO2")):
            values = final[key] - np.mean(final[key])
            power = np.abs(np.fft.rfft(values) / len(values)) ** 2
            k = np.arange(len(power))
            axis.loglog(k[1:], np.maximum(power[1:], 1e-300))
            axis.set(xlabel="Integer Fourier mode", ylabel=f"{key} power"); axis.grid(alpha=0.25)
        fig.suptitle("Uniform profile-grid spectra; diagnostic only")
        fig.savefig(directory / "autoignition_spectra.png", dpi=170); plt.close(fig)
    else:
        fig, axes = plt.subplots(2, 2, figsize=(11, 8), constrained_layout=True)
        for time, values in profiles:
            axes[0, 0].plot(values["x_m"] * 1000, values["p_Pa"] / 1000, label=f"{time*1e6:.3g} µs")
        axes[0, 0].set(xlabel="x [mm]", ylabel="p [kPa]"); axes[0, 0].legend()
        axes[0, 1].plot(final["x_m"] * 1000, final["T_K"])
        axes[0, 1].set(xlabel="x [mm]", ylabel="T [K]")
        for key in ("Y_H2", "Y_O2", "Y_H2O", "Y_OH"):
            axes[1, 0].plot(final["x_m"] * 1000, final[key], label=key)
        axes[1, 0].set(xlabel="x [mm]", ylabel="Mass fraction"); axes[1, 0].legend()
        axes[1, 1].plot(history["time_s"] * 1e6, history["shock_position_m"] * 1000)
        axes[1, 1].set(xlabel="t [µs]", ylabel="Detected shock x [mm]")
        for axis in axes.flat:
            axis.grid(alpha=0.25)
        fig.suptitle("Detonation — current-model variant")
        fig.savefig(directory / "detonation_profiles.png", dpi=170); plt.close(fig)


def profile_difference(first: Path, second: Path) -> dict:
    """Same physical time and coordinates; no translation to hide front-position error."""
    import numpy as np
    a, b = table(snapshots(first)[-1][1]), table(snapshots(second)[-1][1])
    if abs(float(a["time_s"][0] - b["time_s"][0])) > 1e-12:
        raise ValueError("refinement profiles have different final times")
    if not np.array_equal(a["x_m"], b["x_m"]):
        raise ValueError("refinement profiles must use the same --profile-points and domain")
    fields = ("T_K", "p_Pa", "u_m_per_s", "rho_kg_per_m3", "Y_H2", "Y_HO2")
    return {key: float(np.sqrt(np.mean((a[key] - b[key]) ** 2))) for key in fields}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--fit-left", type=float, default=0.04)
    parser.add_argument("--fit-right", type=float, default=0.15)
    parser.add_argument("--auto-reference", type=Path)
    parser.add_argument("--no-plots", action="store_true")
    args = parser.parse_args()
    if not args.directory.is_dir():
        parser.error("saved run directory does not exist")
    if args.fit_left >= args.fit_right:
        parser.error("fit-left must be less than fit-right")
    result = analyze(args.directory, args.fit_left, args.fit_right,
                     args.auto_reference, not args.no_plots)
    print(json.dumps(result, indent=2, allow_nan=False))
    return 0 if result["numerical_health"] == "PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main())
