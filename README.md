[![INFORMS Journal on Computing](https://INFORMSJoC.github.io/logos/INFORMS_Journal_on_Computing_Header.jpg)](https://pubsonline.informs.org/journal/ijoc)

# Approximating the Performance of Three-State Emergency Service Systems

This archive contains the Python code and settings for the synthetic experiments in the paper by Tianyi Ma, Cheng Hua, and Arthur J. Swersey, along with an interactive software tool. The software is distributed in association with the [INFORMS Journal on Computing](https://pubsonline.informs.org/journal/ijoc) under the [MIT License](LICENSE).

## Cite

Please cite both the paper and the software archive.

- [Paper DOI (10.1287/ijoc.2025.1468)](https://doi.org/10.1287/ijoc.2025.1468)
- [Software and data DOI (10.1287/ijoc.2025.1468.cd)](https://doi.org/10.1287/ijoc.2025.1468.cd)

Use the following BibTeX entry for the software archive.

```bibtex
@misc{MaHuaSwersey2026,
  author    = {Ma, Tianyi and Hua, Cheng and Swersey, Arthur J.},
  publisher = {INFORMS Journal on Computing},
  title     = {{Approximating the Performance of Three-State Emergency Service Systems}},
  year      = {2026},
  doi       = {10.1287/ijoc.2025.1468.cd},
  url       = {https://github.com/INFORMSJoC/2025.1468},
  note      = {Available for download at https://github.com/INFORMSJoC/2025.1468}
}
```

## Description

In a fire-medic system, a cross-trained unit can be available, busy on a fire call, or busy on a medical call. Our approximation represents each call type as a two-state subsystem and alternates between the two. 

The synthetic experiments compare estimates of unit utilization, mean response time (MRT), and target-time compliance (TTC) with exact hypercube and simulation benchmarks. The St. Paul example uses the city's census tract layout and synthetic inputs to illustrate the method and the interactive software tool.

The three-state solver and simulator are in `src/Three_States.py`. The patrol model is in `src/PIA.py`, the four-state extension is in `src/Multi_State.py`, and `src/block_prob.py` provides helper functions for blocking probabilities.

## Numerical Experiment

From the repository root, install the dependencies using Python 3.10.

```sh
python -m pip install -r requirements.txt
```

### Synthetic experiments

Run the accuracy experiment for Tables 1-3 in the paper.

```sh
python scripts/run_synthetic.py accuracy
```

Pass one or more experiment names to the same script. For example, `python scripts/run_synthetic.py runtime iterations` generates Figures 2 and 3. Use `python scripts/run_synthetic.py all` to run all synthetic experiments.

| Argument | Experiment |
| --- | --- |
| `accuracy` | Utilization, MRT, and TTC (Tables 1-3) |
| `runtime` | Computation time by fleet size (Figure 2) |
| `iterations` | Iteration counts by fleet size (Figure 3a,b) |
| `pia` | Patrol-initiated activity and calls for service (Table 4) |
| `ties` | Ties in dispatch preferences (Tables EC.6.1 and EC.6.2) |
| `four-state` | Four-state extension (Table EC.7.1) |

Synthetic results are generated from [the experiment settings](data/synthetic_experiments.json) and are written to `results/`. Use `--config` to select another JSON configuration or `--output-dir` to choose another destination.

### St. Paul experiment

Run the service-time distribution experiment from Table 5 and Figure EC.4.1 on the synthetic St. Paul case. 

```sh
python scripts/run_real.py
```

The St. Paul results reported in the paper and archived in `results/` were generated from the original St. Paul Fire Department data, and the public script `scripts/run_real.py` uses [synthetic inputs](data/synthetic_map.json) to protect the confidentiality of those data. The default output directory is `results/`. Use `--time-horizon` to set the simulated hours or `--output-dir` to choose another destination. 

## Interactive Tool

Run the offline interactive software tool from the repository root after installing `requirements.txt`.

```sh
python Map_Tool/map_hypercube.py
```

The map uses the St. Paul, Minnesota, census tract layout. The offline interactive software tool uses synthetic [real case inputs](data/synthetic_map.json), including station locations, demand shares, arrival and service rates, travel speeds, and response-time offsets to protect the original data. The interactive software tool allow the user to add or move fire, medical, and cross-trained units to see how the deployment affects mean response times and unit utilization.

<img src="assets/Saint_Paul.png" alt="St. Paul interactive map showing unit locations and district mean response times" width="600">

### Map read

- The utilization of every unit in both calls is shown around the icon.
- Mean response time for each district is displayed on the map:
  - The values, plotted in black in the middle of each district, show the Mean Response Time (MRT).
  - Districts are color-coded, with green denoting shorter response times and red denoting longer response times.
  - Total response times for both the fire and EMS systems are displayed at the bottom.
- Values are immediately updated after each configuration change.

### Map controls

User can drag existing units on the map to change their locations; drag from the right sidebar to add units, including a joint unit (black circle), an EMS unit (red square), and a fire unit (blue square); right-click on units on the map to delete a unit; and clear all units.

|Icon| Meaning                                | Action                                                       |
| -- | --------------------------------------------- | ------------------------------------------------------------ |
|<img src="./assets/joint.png" alt="joint" width="40" />| Joint unit                                    | Drag from the sidebar to add a station.<br>Drag units on the map to change their location.<br>Right-click to delete from the map |
|<img src="./assets/fire.png" alt="fire" width="40" />| Fire unit                                     | Drag from the sidebar to add a unit.<br>Drag units on the map to change their location.<br>Right-click to delete a unit from the map. |
|<img src="./assets/med.png" alt="med" width="40" />| Medical unit                                  | Drag from the sidebar to add a unit.<br>Drag units on the map to change their location.<br>Right-click to delete a unit from the map. |
|<img src="./assets/start.png" alt="start" width="40" />| Begin evaluation                              | Left-click to run.                                           |
|<img src="./assets/stpaul.jpg" alt="stpaul" width="40" />| Allocate units<br>based on real configuration | Left-click to show the configuration.                        |
|<img src="./assets/switch.png" alt="switch" width="40" />| Switch between<br>fire and EMS assessment     | Left-click to switch.                                        |
|<img src="./assets/uti.png" alt="uti" width="40" />| Show or hide<br>unit utilization              | Left-click to switch.                                        |
|<img src="./assets/clear-icon.png" alt="clear-icon" width="40" />| Clear all units on the map                    | Left-click to clear.                                         |

## Support

For questions about the code or interactive tool, contact [Tianyi Ma](mailto:tm693@cornell.edu) or [Cheng Hua](mailto:cheng.hua@sjtu.edu.cn).
