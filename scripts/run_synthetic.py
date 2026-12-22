"""Generate the paper's synthetic experiment tables as CSV and figures as PNG."""

import argparse
import csv
import json
import sys
import tempfile
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from Multi_State import Multi_State_Hypercube
from PIA import Get_Patrol_Lambda, PIA_Test
from Three_States import Three_State_Hypercube

DEFAULT_CONFIG = ROOT / "data" / "synthetic_experiments.json"
DEFAULT_RESULTS = ROOT / "results"
UPDATE_METHODS = ("multi-update", "one-update")


def experiment_rng(name):
    run_seed = np.random.SeedSequence()
    print(f"{name} run seed: {run_seed.entropy}", flush=True)
    return np.random.default_rng(run_seed)


def draw_seeds(rng, size):
    """Draw Python integers in the range accepted by NumPy's seed function."""
    return rng.integers(2**32, size=size).tolist()


def write_csv(path, rows):
    if not rows:
        raise ValueError(f"No rows to export to {path}. Check the experiment settings.")
    path.parent.mkdir(parents=True, exist_ok=True)
    temp_file = tempfile.NamedTemporaryFile(
        mode="w", encoding="utf-8", newline="", dir=path.parent, delete=False
    )
    temp_path = Path(temp_file.name)
    try:
        with temp_file:
            writer = csv.DictWriter(temp_file, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
        temp_path.replace(path)
    finally:
        temp_path.unlink(missing_ok=True)


def summarize(rows, keys, measures, *, include_std=False):
    groups = {}
    for row in rows:
        key = tuple(row[column] for column in keys)
        groups.setdefault(key, []).append(row)

    summaries = []
    for key, group in groups.items():
        summary = dict(zip(keys, key))
        for measure in measures:
            values = [row[measure] for row in group]
            summary[f"mean_{measure}"] = np.mean(values)
            if include_std:
                summary[f"std_{measure}"] = np.std(values)
        summaries.append(summary)
    return summaries


def relative_error_pct(estimate, reference):
    estimate = np.asarray(estimate)
    reference = np.asarray(reference)
    if not np.all(np.isfinite(reference) & (reference > 0)):
        raise ValueError("Relative errors require positive, finite reference values.")
    if not np.all(np.isfinite(estimate)):
        raise ValueError("The experiment produced a nonfinite estimate.")
    return 100 * np.mean(np.abs(estimate - reference) / reference)


def initialize_subsystems(
    subsystems, settings, seed, *, myopic=True, service_seeds=None, tie_size=1
):
    travel_min, travel_max = settings["response_time_bounds"]
    for index, sub in enumerate(subsystems):
        if service_seeds is not None:
            sub.Random_Mu(
                settings["service_rate"],
                radius=settings["service_rate_radius"],
                seed=service_seeds[index],
            )
        sub.Random_Pref(seed=seed)
        times = sub.Random_Time_Mat(t_min=travel_min, t_max=travel_max, seed=seed)
        if tie_size > 1:
            sub.Update_Parameters(t_mat=np.repeat(times[:, ::tie_size], tie_size, axis=1))
        sub.Random_Fraction(seed=seed)
        if myopic:
            sub.Myopic_Policy(source="t_mat")


def three_state_case(units, regions, arrival_rate, service_rate):
    system = Three_State_Hypercube(
        {"Lambda_1": arrival_rate, "Lambda_2": arrival_rate,
         "Mu_1": service_rate, "Mu_2": service_rate}
    )
    system.Update_Parameters(N=units, N_1=0, N_2=0, K=regions)
    system.Creat_Two_Subsystems()
    return system


def approximate(system, method, epsilon):
    system.Reset_Alpha()
    start = time.time()
    system.Linear_Alpha(
        normalize=True, use_effective_lambda=method != "LHDA",
        once=method == "one-update", epsilon=epsilon,
    )
    return time.time() - start


def total_utilization(system):
    return system.sub1.rho_approx + system.sub2.rho_approx


def ttc_from_dispatch(dispatch, masks):
    return [np.sum(fractions * in_time) for fractions, in_time in zip(dispatch, masks)]


def compare_three_state(units, arrival_rate, seed, settings, simulation, *, target_ratios):
    """Measure utilization, MRT, and TTC from the same run of each method."""
    system = three_state_case(
        units, settings["regions"], arrival_rate, settings["service_rate"]
    )
    subsystems = (system.sub1, system.sub2)
    initialize_subsystems(subsystems, settings, seed, service_seeds=(seed, seed))
    travel_times = [sub.data_dict["t_mat"] for sub in subsystems]
    ttc_masks = {
        ratio: [times < ratio * np.mean(times) for times in travel_times]
        for ratio in target_ratios
    }

    exact_rho = sum(system.Solve_3state_Hypercube())
    exact_mrt_1, exact_mrt_2, exact_dispatch = system.Get_MRT_3state(return_dispatch=True)
    exact_ttc = {
        ratio: ttc_from_dispatch(exact_dispatch, masks) for ratio, masks in ttc_masks.items()
    }

    def errors(utilization, mrt, dispatch):
        ttc_errors = {
            ratio: relative_error_pct(ttc_from_dispatch(dispatch, masks), exact_ttc[ratio])
            for ratio, masks in ttc_masks.items()
        }
        return (
            relative_error_pct(utilization, exact_rho),
            relative_error_pct(mrt, (exact_mrt_1, exact_mrt_2)),
            ttc_errors,
        )

    def approximation_errors(elapsed):
        mrt = system.Get_MRT_Approx_3state()[:2]
        dispatch = (system.sub1.q_nj, system.sub2.q_nj)
        return (elapsed, *errors(total_utilization(system), mrt, dispatch))

    results = {
        method: approximation_errors(approximate(system, method, settings["epsilon"]))
        for method in UPDATE_METHODS
    }
    # The paper uses one-update busy-count distributions to compute dispatch fractions from LHDA utilization.
    one_update_p_n = tuple(sub.P_n.copy() for sub in subsystems)
    elapsed = approximate(system, "LHDA", settings["epsilon"])
    for sub, p_n in zip(subsystems, one_update_p_n):
        sub.P_n = p_n
    results["LHDA"] = approximation_errors(elapsed)

    sim = system.Simulator_Mu_nj(
        "vec", service_distribution="exp", seed=seed,
        time_horizon=simulation["horizon_per_unit"] * units,
        time_limit=simulation["time_limit_multiplier"] * results["multi-update"][0],
        return_dispatch=True,
    )
    results["Simulation"] = (sim[5], *errors(sim[2], sim[:2], sim[-1]))
    return results


def export_accuracy(config, output_dir):
    """Export utilization, MRT, and TTC errors for Tables 1-3."""
    setup = config["three_state_defaults"]
    experiment = config["accuracy"]
    target_ratios = experiment["ttc_ratios"]
    if not target_ratios:
        raise ValueError("accuracy.ttc_ratios must contain at least one threshold multiplier.")
    rates = config["arrival_rates_per_unit"]
    rng = experiment_rng("Accuracy")
    seeds_by_rate = draw_seeds(rng, (len(rates), experiment["replications"]))
    rows = []
    ttc_rows = []
    for units in experiment["unit_counts"]:
        for rate, seeds in zip(rates, seeds_by_rate):
            for seed in seeds:
                results = compare_three_state(
                    units, rate * units, seed, setup, experiment["simulation"],
                    target_ratios=target_ratios,
                )
                for method, (_, utilization, mrt, ttc_errors) in results.items():
                    run = {
                        "offered_load": rate / setup["service_rate"],
                        "method": method,
                    }
                    rows.append({
                        "units": units, **run,
                        "utilization_error_pct": utilization, "mrt_error_pct": mrt,
                    })
                    for ratio, ttc_error in ttc_errors.items():
                        ttc_rows.append({
                            "units": units, "ttc_ratio": ratio, **run, "ttc_error_pct": ttc_error,
                        })
    keys = ("units", "offered_load", "method")
    for filename, measure in (
        ("table_01_utilization.csv", "utilization_error_pct"),
        ("table_02_mrt.csv", "mrt_error_pct"),
    ):
        write_csv(output_dir / filename, summarize(rows, keys, (measure,)))
    ttc_keys = ("units", "ttc_ratio", "offered_load", "method")
    write_csv(output_dir / "table_03_ttc.csv", summarize(ttc_rows, ttc_keys, ("ttc_error_pct",)))


def scaling_cases(config, name):
    setup = config["three_state_defaults"]
    scaling = config["scaling"]
    experiment = config[name]
    rng = experiment_rng(name.capitalize())
    for units in range(
        experiment["first_unit_count"],
        experiment["last_unit_count"] + 1,
        experiment["unit_count_step"],
    ):
        for seed, second_service_seed in draw_seeds(rng, (experiment["replications"], 2)):
            system = three_state_case(
                units, units * scaling["regions_per_unit"],
                scaling["arrival_rate_per_call_type"], setup["service_rate"],
            )
            initialize_subsystems(
                (system.sub1, system.sub2), setup, seed, myopic=False,
                service_seeds=(seed, second_service_seed),
            )
            yield system, units


def plot_error_bars(path, rows, measure, label, *, tick_step, figsize, y_ticks=None):
    from matplotlib import rc_context
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure

    path.parent.mkdir(parents=True, exist_ok=True)
    with rc_context({"font.family": "serif"}):
        figure = Figure(figsize=figsize)
        FigureCanvasAgg(figure)
        axes = figure.subplots()
        units = [row["units"] for row in rows]
        axes.errorbar(
            units, [row[f"mean_{measure}"] for row in rows],
            yerr=[row[f"std_{measure}"] for row in rows],
            fmt="o", markersize=4, capsize=4, color="black",
        )
        tick_units = [count for count in units if count % tick_step == 0]
        axes.set_xticks(tick_units or units)
        axes.set_xlabel("Number of Units")
        axes.set_ylabel(label)
        if y_ticks is not None:
            axes.set_yticks(y_ticks)
        axes.set_ylim(bottom=0)
        axes.grid(linestyle="--", color="0.75")
        figure.tight_layout()
        figure.savefig(path, dpi=150)


def export_runtime(config, output_dir):
    """Plot computation time by fleet size for Figure 2."""
    rows = []
    epsilon = config["three_state_defaults"]["epsilon"]
    for system, units in scaling_cases(config, "runtime"):
        # Populate the cached preference groups before timing the one-update method.
        approximate(system, "multi-update", epsilon)
        approximate(system, "one-update", epsilon)
        rows.append({"units": units, "seconds": system.time_linearalpha})
    summary = summarize(rows, ("units",), ("seconds",), include_std=True)
    plot_error_bars(
        output_dir / "figure_02_runtime.png", summary,
        "seconds", "Time (s)", tick_step=5, figsize=(10, 4),
    )


def export_iterations(config, output_dir):
    """Plot iteration counts at both tolerances for Figure 3(a) and (b)."""
    experiment = config["iterations"]
    rows = []
    for system, units in scaling_cases(config, "iterations"):
        for panel, epsilon in experiment["panels"].items():
            approximate(system, "one-update", epsilon)
            rows.append({"units": units, "panel": panel, "epsilon": epsilon, "iterations": system.ite})
    summary = summarize(rows, ("units", "panel", "epsilon"), ("iterations",), include_std=True)
    for panel in experiment["panels"]:
        panel_rows = [row for row in summary if row["panel"] == panel]
        plot_error_bars(
            output_dir / f"figure_03{panel}_iterations.png", panel_rows,
            "iterations", "Iterations", tick_step=20, figsize=(6, 4), y_ticks=range(5),
        )


def export_pia(config, output_dir):
    """Export Table 4 for CFS loads relative to the fleet's service capacity."""
    experiment = config["pia"]
    units = experiment["units"]
    service_rate = experiment["cfs_service_rate"]
    cfs_capacity = units * service_rate
    cfs_loads = experiment["cfs_arrival_to_service_ratios"]

    rng = experiment_rng("PIA")
    # Pair the two patrol cases on the same instances at each CFS arrival rate.
    seeds_by_load = draw_seeds(rng, (len(cfs_loads), experiment["replications"]))
    rows = []
    for case in experiment["cases"]:
        for cfs_load, seeds in zip(cfs_loads, seeds_by_load):
            cfs_rate = cfs_load * cfs_capacity
            pia_rate = Get_Patrol_Lambda(cfs_rate, case["A"], case["B"], case["beta"])
            for seed in seeds:
                rho, rho_pia, rho_ours, mrt, mrt_pia, mrt_ours, *_ = PIA_Test(
                    units, experiment["regions"], cfs_rate, service_rate,
                    pia_rate, experiment["pia_service_rate"], seed=seed,
                    response_time_bounds=experiment["response_time_bounds"],
                )
                for method, rho_estimate, mrt_estimate in (
                    ("Larson and McKnew", rho_pia, mrt_pia),
                    ("Our method", rho_ours, mrt_ours),
                ):
                    rows.append({
                        "case": case["case"], "paper_cfs_offered_load": cfs_load, "method": method,
                        "utilization_error_pct": relative_error_pct(rho_estimate, rho),
                        "mrt_error_pct": relative_error_pct(mrt_estimate, mrt),
                    })
    keys = ("case", "paper_cfs_offered_load", "method")
    write_csv(
        output_dir / "table_04_pia.csv",
        summarize(rows, keys, ("mrt_error_pct", "utilization_error_pct")),
    )


def simulation_horizon(rate, schedule):
    for upper, horizon in schedule:
        if upper is None or rate <= upper:
            return horizon
    raise ValueError(f"No simulation horizon is configured for arrival rate {rate:g}.")


def export_dispatch_ties(config, output_dir):
    """Export utilization and MRT errors with dispatch ties for Tables EC.6.1 and EC.6.2."""
    setup = config["three_state_defaults"]
    experiment = config["dispatch_ties"]
    rng = experiment_rng("Ties")
    rows = []
    for batch in experiment["batches"]:
        tie_size = batch["units_per_station"]
        for rate in config["arrival_rates_per_unit"]:
            horizon = simulation_horizon(rate, batch["horizon_by_max_arrival_rate_per_unit"])
            for units in batch["unit_counts"]:
                for seed in draw_seeds(rng, experiment["replications"]):
                    system = three_state_case(
                        units, setup["regions"], rate * units, setup["service_rate"]
                    )
                    initialize_subsystems((system.sub1, system.sub2), setup, seed, tie_size=tie_size)
                    elapsed = approximate(system, "one-update", setup["epsilon"])
                    rho = total_utilization(system).reshape(-1, tie_size).sum(axis=1)
                    mrt = system.Get_MRT_Approx_3state()[:2]

                    sim = system.Simulator_Mu_nj_Tie(
                        "num", service_distribution="exp", seed=seed, time_horizon=horizon,
                        time_limit=experiment["time_limit_multiplier"] * elapsed,
                        tie=tie_size,
                    )
                    sim_rho = sim[2].reshape(-1, tie_size).sum(axis=1)
                    rows.append({
                        "units": units, "units_per_station": tie_size,
                        "offered_load": rate / setup["service_rate"],
                        "utilization_error_pct": relative_error_pct(rho, sim_rho),
                        "mrt_error_pct": relative_error_pct(mrt, sim[:2]),
                    })
    keys = ("units", "units_per_station", "offered_load")
    for filename, measure in (
        ("table_ec_06_01_tie_utilization.csv", "utilization_error_pct"),
        ("table_ec_06_02_tie_mrt.csv", "mrt_error_pct"),
    ):
        write_csv(output_dir / filename, summarize(rows, keys, (measure,)))


def export_four_state(config, output_dir):
    """Export four-state approximation errors for Table EC.7.1."""
    setup = config["three_state_defaults"]
    experiment = config["four_state"]
    mu = setup["service_rate"]
    rates = experiment["arrival_rates_per_unit"]
    rng = experiment_rng("Four-state")
    seeds_by_rate = draw_seeds(rng, (len(rates), experiment["replications"]))
    rows = []
    for units in experiment["unit_counts"]:
        for rate, seeds in zip(rates, seeds_by_rate):
            arrival_rate = rate * units
            horizon = simulation_horizon(arrival_rate, experiment["horizon_by_max_arrival_rate"])
            for seed in seeds:
                system = Multi_State_Hypercube({
                    "Lambda_1": arrival_rate, "Lambda_2": arrival_rate, "Lambda_3": arrival_rate,
                    "Mu_1": mu, "Mu_2": mu, "Mu_3": mu,
                })
                system.Update_Parameters(N=units, N_1=0, N_2=0, N_3=0, K=setup["regions"])
                system.Creat_Three_Subsystems()
                subsystems = (system.sub1, system.sub2, system.sub3)
                initialize_subsystems(subsystems, setup, seed, service_seeds=(seed, seed, seed))
                thresholds = [experiment["ttc_ratio"] * np.mean(sub.data_dict["t_mat"]) for sub in subsystems]

                system.Reset_Alpha()
                start = time.time()
                system.Linear_Alpha(normalize=True, use_effective_lambda=True, epsilon=setup["epsilon"])
                elapsed = time.time() - start
                rho = sum(sub.rho_approx for sub in subsystems)
                mrt = system.Get_MRT_Approx_multistate()[:3]
                ttc = system.Get_PCT_Approx_multistate(*thresholds)[:3]
                sim = system.Simulator_Mu_nj(
                    "vec", seed=seed, time_horizon=horizon,
                    time_limit=experiment["time_limit_multiplier"] * elapsed,
                    time_threshold_1=thresholds[0], time_threshold_2=thresholds[1],
                    time_threshold_3=thresholds[2],
                )
                rows.append({
                    "units": units, "offered_load": rate / mu,
                    "ttc_error_pct": relative_error_pct(ttc, sim[11:14]),
                    "utilization_error_pct": relative_error_pct(rho, sim[3]),
                    "mrt_error_pct": relative_error_pct(mrt, sim[:3]),
                })
    keys = ("units", "offered_load")
    measures = ("utilization_error_pct", "mrt_error_pct", "ttc_error_pct")
    write_csv(output_dir / "table_ec_07_01_four_state.csv", summarize(rows, keys, measures))


EXPERIMENTS = {
    "accuracy": export_accuracy,
    "runtime": export_runtime,
    "iterations": export_iterations,
    "pia": export_pia,
    "ties": export_dispatch_ties,
    "four-state": export_four_state,
}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "experiment", nargs="+", choices=(*EXPERIMENTS, "all"),
        help="accuracy exports utilization, MRT, and TTC together (Tables 1 through 3).",
    )
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG, help="JSON experiment settings.")
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_RESULTS,
                        help="Directory for generated tables and figures (default is results/).")
    args = parser.parse_args()

    with args.config.open(encoding="utf-8") as file:
        config = json.load(file)
    names = EXPERIMENTS if "all" in args.experiment else dict.fromkeys(args.experiment)
    for name in names:
        print(f"Running {name}", flush=True)
        EXPERIMENTS[name](config, args.output_dir)
    print(f"Results written to {args.output_dir.resolve()}")


if __name__ == "__main__":
    main()
