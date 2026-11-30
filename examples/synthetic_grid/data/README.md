# Synthetic pre-expansion networks

[Download the six network cases (ZIP, 82 KiB)](synthetic_pre_gtep_networks.zip?raw=true)

These cases provide editable inputs for the generation and transmission expansion planning (GTEP) and integrated maintenance scheduling (IMS) example. All six were generated with seed 17. Their nodes, assets and operating profiles are fictional. The European networks used to obtain the paper's results are separate research data.

| Archive directories | AC buses | Operating regions | AC corridors | DC links in 2025 / 2030 / 2040 |
| --- | ---: | ---: | ---: | ---: |
| `k128/{2025,2030,2040}/` | 128 | 12 | 263 | 7 / 12 / 16 |
| `k256/{2025,2030,2040}/` | 256 | 20 | 549 | 15 / 25 / 35 |

Each directory describes the network **before** expansion optimisation for that year. It contains `buses.csv`, `lines.csv`, `links.csv`, `thermal.csv`, `renewables.csv` and `case.json`. The two resolutions share hourly system demand and aggregate fleet assumptions within each year. Each has its own transmission topology. The bundled `grid.py` generates hourly demand and renewable capacity factors on request.

## Run an archived case

From the repository root, extract the archive with Python and load a case by its directory. The second command requires the [study environment](../../../README.md#set-up-the-environment) and a Gurobi licence that supports the model size.

```sh
python -m zipfile -e examples/synthetic_grid/data/synthetic_pre_gtep_networks.zip results/synthetic-inputs
python run_paper.py example --inputs results/synthetic-inputs/k128/2030 --variant both
```

Use `--grid-only` in place of `--variant both` to read and export the case without running either solver. See the [example guide](../README.md) for field units, the time samples and the outputs.

The archive SHA-256 is `61c2899057f68cb2e3af055bf4171bd0d2696575b1fee4efb8e1c62227c78f98`. The enclosed `SHA256SUMS` lists the digest of each input file, the generator and the archive README.
