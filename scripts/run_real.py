"""Generate Table 5 and Figure EC.4.1 for the synthetic St. Paul case."""

import argparse
import csv
import json
import math
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from Three_States import Three_State_Hypercube
from geography import get_distance


CONFIG_PATH = ROOT / "data" / "synthetic_map.json"
DEFAULT_HORIZON = 100_000
CV_VALUES = (1 / 5, 1 / 3, 1 / 2, 1 / math.sqrt(2), 1.0, math.sqrt(2), 2.0, 3.0, 5.0)
DISTRIBUTIONS = {
    "exp": "Exponential",
    "gamma": "Gamma",
    "lognormal": "Lognormal",
    "weibull": "Weibull",
    "pareto": "Pareto I",
}


def build_case(config):
    regions = config["regions"]
    stations = config["synthetic_stations"]
    ems = config["synthetic_services"]["ems"]
    fire = config["synthetic_services"]["fire"]
    points_by_kind = {
        kind: [station["lat_lon"] for station in stations if station["kind"] == kind]
        for kind in ("ems", "fire", "joint")
    }
    ems_points = points_by_kind["ems"]
    fire_points = points_by_kind["fire"]
    joint_points = points_by_kind["joint"]
    tract_points = [region["lat_lon"] for region in regions]

    # The distribution study measures MRT from the travel-time matrices.
    ems_km = get_distance(tract_points, ems_points + joint_points) / 1000.0
    fire_km = get_distance(tract_points, fire_points + joint_points) / 1000.0
    t_ems = 60.0 * ems_km / ems["travel_speed_km_per_hour"]
    t_fire = 60.0 * fire_km / fire["travel_speed_km_per_hour"]

    system = Three_State_Hypercube({
        "Lambda_1": ems["arrival_rate_per_hour"],
        "Mu_1": ems["service_rate_per_hour"],
        "Lambda_2": fire["arrival_rate_per_hour"],
        "Mu_2": fire["service_rate_per_hour"],
    })
    system.Update_Parameters(
        N=len(stations), N_1=len(ems_points), N_2=len(fire_points), K=len(regions),
        frac_j_1=np.array([region["synthetic_ems_share"] for region in regions]),
        frac_j_2=np.array([region["synthetic_fire_share"] for region in regions]),
        t_mat_1=t_ems, t_mat_2=t_fire,
        pre_list_1=t_ems.argsort(axis=1), pre_list_2=t_fire.argsort(axis=1),
    )
    system.Creat_Two_Subsystems()
    return system


def approximate(system):
    system.Linear_Alpha(once=True, normalize=True, epsilon=0.0001)

    n_ems = system.data_dict_1["N_1"]
    n_fire = system.data_dict_1["N_2"]
    rho_ems, rho_fire = system.sub1.rho_approx, system.sub2.rho_approx
    rho = np.concatenate((rho_ems[:n_ems], rho_fire[:n_fire], rho_ems[n_ems:] + rho_fire[n_fire:]))
    mrt_ems, mrt_fire, mrt_ems_j, mrt_fire_j = system.Get_MRT_Approx_3state()
    return rho, np.array([mrt_ems, mrt_fire]), np.stack((mrt_ems_j, mrt_fire_j))


def simulate(system, distribution, cv, seed, horizon):
    # Keep the mean service time fixed within each service across distributions and CV values.
    mrt_ems, mrt_fire, rho, _, _, _, mrt_ems_j, mrt_fire_j, *_ = system.Simulator_Mu_nj(
        "homo", service_distribution=distribution, cv=cv, seed=seed,
        time_horizon=horizon, time_limit=math.inf,
    )
    return rho, np.array([mrt_ems, mrt_fire]), np.stack((mrt_ems_j, mrt_fire_j))


def relative_error_pct(estimate, reference):
    if not np.all(np.isfinite(reference) & (reference > 0)):
        raise ValueError("The simulation produced an undefined or zero reference. Increase --time-horizon.")
    if not np.all(np.isfinite(estimate)):
        raise ValueError("The experiment produced a nonfinite estimate.")
    return 100.0 * np.abs(estimate - reference) / reference


def export_table_5(output_dir, rows):
    """Write one-update mean errors by service-time distribution and CV for Table 5."""
    path = output_dir / "table_05_service_distributions.csv"
    with path.open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=("distribution", "cv", "utilization_error_pct", "mrt_error_pct"))
        writer.writeheader()
        writer.writerows(rows)


def export_figure_ec_4_1(output_dir, unit_errors, tract_errors):
    """Plot the one-update errors at CV = 1 for Figure EC.4.1(a) and (b)."""
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure

    panels = (
        (unit_errors, "Utilization Error (%)", "figure_ec_04_01a_utilization.png"),
        (tract_errors, "Mean Response Time Error (%)", "figure_ec_04_01b_mrt.png"),
    )
    for values, ylabel, name in panels:
        figure = Figure(figsize=(8.5, 6), layout="constrained")
        FigureCanvasAgg(figure)
        ax = figure.subplots()
        ax.boxplot(values, tick_labels=list(DISTRIBUTIONS.values()),
                   medianprops={"color": "red", "linewidth": 2})
        ax.set_ylabel(ylabel, fontsize=18)
        ax.tick_params(labelsize=15)
        ax.set_ylim(bottom=0)
        figure.savefig(output_dir / name, dpi=200)


def run(system, output_dir, horizon):
    rho, mrt, mrt_j = approximate(system)
    cases = [(dist, cv) for dist in DISTRIBUTIONS for cv in CV_VALUES if dist != "exp" or cv == 1.0]
    # Pair the arrival streams across CVs and distributions with a fresh seed each run.
    seed = int(np.random.SeedSequence().generate_state(1)[0])
    print(f"Simulation seed: {seed}", flush=True)

    rows, unit_errors, tract_errors = [], [], []
    for index, (dist, cv) in enumerate(cases, 1):
        label = DISTRIBUTIONS[dist]
        print(f"[{index}/{len(cases)}] {label}, CV = {cv:.6g}", flush=True)
        rho_ref, mrt_ref, mrt_j_ref = simulate(system, dist, cv, seed, horizon)
        rho_error = relative_error_pct(rho, rho_ref)

        rows.append({
            "distribution": label,
            "cv": cv,
            "utilization_error_pct": rho_error.mean(),
            "mrt_error_pct": relative_error_pct(mrt, mrt_ref).mean(),
        })
        if cv == 1.0:
            unit_errors.append(rho_error)
            tract_errors.append(relative_error_pct(mrt_j, mrt_j_ref).mean(axis=0))

    export_table_5(output_dir, rows)
    export_figure_ec_4_1(output_dir, unit_errors, tract_errors)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--time-horizon", type=float, default=DEFAULT_HORIZON,
                        help="Simulated hours per condition (default: %(default)s).")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "results",
                        help="Directory for the CSV and figures. Matching files are replaced (default is results/).")
    args = parser.parse_args()
    if not math.isfinite(args.time_horizon) or args.time_horizon <= 0:
        parser.error("--time-horizon must be a positive, finite number of hours.")

    with CONFIG_PATH.open(encoding="utf-8") as file:
        system = build_case(json.load(file))
    args.output_dir.mkdir(parents=True, exist_ok=True)
    run(system, args.output_dir, args.time_horizon)
    print(f"Results written to {args.output_dir.resolve()}")


if __name__ == "__main__":
    main()
