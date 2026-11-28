from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from hydro.disaggregation.hydro_bus_disaggregation import (
    BusMeta,
    aggregate_capacity_rows,
    build_country_plant_type_profiles,
    build_inflow_groups,
    build_inflow_rows,
    build_load_shares_by_source_country,
    build_target_rows,
    keep_phs_component_map,
    load_inflows,
    parse_float,
    regions_requiring_nc_profiles,
)
from tyndp_common.country_clusters import CountryClusterMap


class LoadShareTests(unittest.TestCase):
    def test_missing_load_scores_fall_back_to_equal_ac_shares(self) -> None:
        shares = build_load_shares_by_source_country(
            {"DE": {"ac-a", "ac-b", "cl_dc_helper"}},
            {},
            {"unrelated": 100.0, "cl_dc_helper": 200.0},
            CountryClusterMap({}, {}, {}),
        )

        self.assertEqual(shares, {"DE": {"ac-a": 0.5, "ac-b": 0.5}})

    def test_only_hvdc_candidates_do_not_receive_load_shares(self) -> None:
        shares = build_load_shares_by_source_country(
            {"DE": {"cl_dc_helper"}},
            {},
            {},
            CountryClusterMap({}, {}, {}),
        )

        self.assertEqual(shares, {"DE": {}})

    def test_existing_load_scores_preserve_weighted_shares(self) -> None:
        shares = build_load_shares_by_source_country(
            {"DE": {"ac-a", "ac-b", "ac-unscored", "cl_dc_helper"}},
            {},
            {"ac-a": 1.0, "ac-b": 3.0, "cl_dc_helper": 200.0},
            CountryClusterMap({}, {}, {}),
        )

        self.assertEqual(shares, {"DE": {"ac-a": 0.25, "ac-b": 0.75}})


def capacity(
    country: str,
    plant_type: str,
    technology: str,
    *,
    turb: float = 100.0,
    pump: float = 0.0,
    storage: float = 1000.0,
) -> dict[str, object]:
    return {
        "country": country,
        "ref_year": 2030,
        "plant_type": plant_type,
        "technology": technology,
        "installed_turb_mw": turb,
        "installed_pump_mw": pump,
        "installed_storage_mwh": storage,
    }


class PhsRoutingTests(unittest.TestCase):
    def test_complete_explicit_zero_profile_can_be_preserved(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "inflows.csv"
            rows = ["country,ref_year,weather_year,week,plant_type,technology,inflow_mwh_week"]
            rows.extend(
                f"IT,2030,{weather_year},{week},ror,open_loop,0"
                for weather_year in range(1982, 2017)
                for week in range(1, 54)
            )
            path.write_text("\n".join(rows), encoding="utf-8")
            profiles, _diag, _flags, meta, _redirected = load_inflows(
                path,
                2030,
                {("IT", "ror", "open_loop"): [("IT", "ror", "open_loop")]},
                True,
            )

        self.assertFalse(meta[("IT", "ror", "open_loop")]["all_years_missing_or_zero"])
        self.assertTrue(meta[("IT", "ror", "open_loop")]["zero_inflow_expected"])
        self.assertEqual(len(profiles), 35 * 52)
        self.assertEqual(set(profiles.values()), {0.0})

    def test_nc_profiles_are_only_required_for_missing_open_loop_inflows(self) -> None:
        target = {
            ("AT", "ror", "open_loop", "bus-a"): {"turbine_mw": 10.0},
            ("CH", "wr", "open_loop", "bus-b"): {"turbine_mw": 20.0},
        }
        combo_meta = {
            ("AT", "ror", "open_loop"): {"all_years_missing_or_zero": False},
            ("CH", "wr", "open_loop"): {"all_years_missing_or_zero": True},
        }

        self.assertEqual(
            regions_requiring_nc_profiles(combo_meta, target, False),
            {"CH"},
        )

    def test_open_phs_is_closed_only_if_natural_hydro_can_receive_its_inflow(self) -> None:
        rows = [
            capacity("DE", "wr", "open_loop"),
            capacity("DE", "ror", "open_loop", storage=0.0),
            capacity("DE", "phs", "open_loop", pump=80.0),
            capacity("DE", "phs", "closed_loop", pump=40.0),
            capacity("NO", "ror", "open_loop", storage=0.0),
            capacity("NO", "phs", "open_loop", pump=20.0),
            capacity("CH", "phs", "open_loop", pump=30.0),
            capacity("CH", "phs", "closed_loop", pump=10.0),
            capacity("DK", "wr", "open_loop", storage=0.0),
            capacity("DK", "phs", "open_loop", pump=15.0),
        ]

        component_map = keep_phs_component_map(rows)

        self.assertEqual(
            component_map[("DE", "phs", "closed_loop")],
            [("DE", "phs", "closed_loop"), ("DE", "phs", "open_loop")],
        )
        self.assertEqual(
            component_map[("NO", "phs", "closed_loop")],
            [("NO", "phs", "open_loop")],
        )
        self.assertEqual(component_map[("CH", "phs", "open_loop")], [("CH", "phs", "open_loop")])
        self.assertEqual(component_map[("CH", "phs", "closed_loop")], [("CH", "phs", "closed_loop")])
        self.assertEqual(component_map[("DK", "ror", "open_loop")], [("DK", "wr", "open_loop")])
        self.assertEqual(component_map[("DK", "phs", "closed_loop")], [("DK", "phs", "open_loop")])

    def test_explicit_phs_keeps_pump_capacity(self) -> None:
        rows = [capacity("DE", "phs", "open_loop", pump=80.0)]
        phs_rows = aggregate_capacity_rows(
            rows,
            {("DE", "phs", "closed_loop"): [("DE", "phs", "open_loop")]},
        )
        resolved_rows = aggregate_capacity_rows(
            rows,
            {("DE", "wr", "open_loop"): [("DE", "phs", "open_loop")]},
        )

        self.assertEqual(phs_rows[0]["installed_pump_mw"], 80.0)
        self.assertEqual(resolved_rows[0]["installed_pump_mw"], 0.0)

    def test_native_profiles_stay_separate_and_phs_redirect_prefers_wr(self) -> None:
        profiles = {
            ("DE", "ror", "open_loop", 1982, 1): 10.0,
            ("DE", "wr", "open_loop", 1982, 1): 20.0,
        }
        meta = {
            ("DE", "ror", "open_loop"): {"all_years_missing_or_zero": False},
            ("DE", "wr", "open_loop"): {"all_years_missing_or_zero": False},
        }
        redirected = {("DE", 1982, 1): 30.0}
        target = {
            ("DE", "ror", "open_loop", "r1"): {"turb": 100.0, "storage": 0.0},
            ("DE", "wr", "open_loop", "w1"): {"turb": 100.0, "storage": 1000.0},
        }

        groups, _flags = build_inflow_groups(profiles, meta, redirected, target, {}, {}, False)
        week_one = [group for group in groups if group["weather_year"] == 1982 and group["week"] == 1]
        by_source = {str(group["source"]): group for group in week_one}

        self.assertEqual(by_source["tyndp_ror_open_loop"]["eligible_techs"], (("ror", "open_loop"),))
        self.assertEqual(by_source["tyndp_ror_open_loop"]["inflow_mwh_week"], 10.0)
        self.assertEqual(by_source["tyndp_wr_open_loop"]["eligible_techs"], (("wr", "open_loop"),))
        self.assertEqual(by_source["tyndp_wr_open_loop"]["inflow_mwh_week"], 20.0)
        self.assertEqual(
            by_source["tyndp_phs_open_redirect_to_wr"]["eligible_techs"],
            (("wr", "open_loop"),),
        )
        self.assertEqual(by_source["tyndp_phs_open_redirect_to_wr"]["inflow_mwh_week"], 30.0)

    def test_phs_redirect_uses_ror_only_when_wr_is_absent(self) -> None:
        target = {("NO", "ror", "open_loop", "r1"): {"turb": 100.0, "storage": 0.0}}
        groups, _flags = build_inflow_groups({}, {}, {("NO", 1982, 1): 30.0}, target, {}, {}, False)
        week_one = [group for group in groups if group["weather_year"] == 1982 and group["week"] == 1]

        self.assertEqual(len(week_one), 1)
        self.assertEqual(week_one[0]["source"], "tyndp_phs_open_redirect_to_ror")
        self.assertEqual(week_one[0]["eligible_techs"], (("ror", "open_loop"),))

    def test_nc_total_replaces_zero_type_profiles_for_missing_combos(self) -> None:
        meta = {
            ("DK", "ror", "open_loop"): {"all_years_missing_or_zero": True},
            ("DK", "wr", "open_loop"): {"all_years_missing_or_zero": True},
        }
        target = {
            ("DK", "ror", "open_loop", "r1"): {"turb": 25.0, "storage": 0.0},
            ("DK", "wr", "open_loop", "w1"): {"turb": 75.0, "storage": 100.0},
        }
        nc_totals = {("DK", 1982, 1): 100.0}
        nc_by_type = {
            ("DK", "ror", 1982, 1): 0.0,
            ("DK", "reservoir", 1982, 1): 0.0,
        }

        groups, _flags = build_inflow_groups({}, meta, {}, target, nc_totals, nc_by_type, False)

        self.assertEqual(len(groups), 1)
        self.assertEqual(groups[0]["source"], "nc_total_missing_combos")
        self.assertEqual(groups[0]["inflow_mwh_week"], 100.0)
        self.assertEqual(
            groups[0]["eligible_techs"],
            (("ror", "open_loop"), ("wr", "open_loop")),
        )


class BusInflowAllocationTests(unittest.TestCase):
    def test_ror_uses_turbines_and_wr_uses_storage(self) -> None:
        groups = [
            {
                "country": "DE",
                "weather_year": 1982,
                "week": 1,
                "inflow_mwh_week": 100.0,
                "eligible_techs": (("ror", "open_loop"),),
                "source": "tyndp_ror_open_loop",
            },
            {
                "country": "DE",
                "weather_year": 1982,
                "week": 1,
                "inflow_mwh_week": 100.0,
                "eligible_techs": (("wr", "open_loop"),),
                "source": "tyndp_wr_open_loop",
            },
        ]
        target = {
            ("DE", "ror", "open_loop", "b1"): {"turb": 25.0, "storage": 0.0},
            ("DE", "ror", "open_loop", "b2"): {"turb": 75.0, "storage": 0.0},
            ("DE", "wr", "open_loop", "b1"): {"turb": 90.0, "storage": 800.0},
            ("DE", "wr", "open_loop", "b2"): {"turb": 10.0, "storage": 200.0},
        }
        bus_meta = {
            "b1": BusMeta("b1", "DE", "DE"),
            "b2": BusMeta("b2", "DE", "DE"),
        }

        rows = build_inflow_rows(groups, target, bus_meta, 2030)
        allocated = {
            (str(row["plant_type"]), str(row["bus"])): parse_float(row["allocated_inflow_mwh_week"]) for row in rows
        }

        self.assertEqual(allocated[("ror", "b1")], 25.0)
        self.assertEqual(allocated[("ror", "b2")], 75.0)
        self.assertEqual(allocated[("wr", "b1")], 80.0)
        self.assertEqual(allocated[("wr", "b2")], 20.0)

    def test_unmapped_open_storage_type_without_storage_is_rejected(self) -> None:
        groups = [
            {
                "country": "DK",
                "weather_year": 1982,
                "week": 1,
                "inflow_mwh_week": 100.0,
                "eligible_techs": (("wr", "open_loop"),),
                "source": "nc_tech_missing_combo",
            }
        ]
        target = {
            ("DK", "wr", "open_loop", "b1"): {"turb": 25.0, "storage": 0.0},
            ("DK", "wr", "open_loop", "b2"): {"turb": 75.0, "storage": 0.0},
        }
        bus_meta = {
            "b1": BusMeta("b1", "DK", "DK"),
            "b2": BusMeta("b2", "DK", "DK"),
        }

        with self.assertRaisesRegex(ValueError, "no positive storage capacity"):
            build_inflow_rows(groups, target, bus_meta, 2040)


class ExistingSiteAllocationTests(unittest.TestCase):
    def test_existing_hydro_sites_are_preserved_and_expanded_proportionally(self) -> None:
        constraints = [
            {
                "country": "DE",
                "plant_type": "ror",
                "week": 1,
                "installed_turb_mw": 300.0,
                "installed_storage_mwh": 0.0,
            }
        ]
        current = {
            ("DE", "ror", "b1"): {"turb": 100.0, "storage": 0.0},
            ("DE", "ror", "b2"): {"turb": 50.0, "storage": 0.0},
        }
        profiles = build_country_plant_type_profiles(constraints, current)
        profile = profiles[("DE", "ror", "turb")]
        self.assertAlmostEqual(profile["shares"]["b1"], 2.0 / 3.0)
        self.assertAlmostEqual(profile["shares"]["b2"], 1.0 / 3.0)
        self.assertAlmostEqual(profile["unallocated"], 0.0)
        self.assertAlmostEqual(profile["allocated_total"], 300.0)

    def test_new_hydro_without_any_hydro_site_is_left_unallocated(self) -> None:
        constraints = [
            {
                "country": "DE",
                "plant_type": "ror",
                "week": 1,
                "installed_turb_mw": 50.0,
                "installed_storage_mwh": 0.0,
            }
        ]
        profiles = build_country_plant_type_profiles(constraints, {})
        profile = profiles[("DE", "ror", "turb")]
        self.assertEqual(profile["shares"], {})
        self.assertAlmostEqual(profile["unallocated"], 50.0)

    def test_hydro_target_is_not_allocated_to_another_hydro_type(self) -> None:
        constraints = [
            {
                "country": "DE",
                "plant_type": "ror",
                "week": 1,
                "installed_turb_mw": 50.0,
                "installed_storage_mwh": 0.0,
            }
        ]
        current = {("DE", "wr", "reservoir"): {"turb": 100.0, "storage": 500.0}}
        profiles = build_country_plant_type_profiles(constraints, current)
        profile = profiles[("DE", "ror", "turb")]
        self.assertEqual(profile["shares"], {})
        self.assertAlmostEqual(profile["unallocated"], 50.0)

    def test_storage_uses_same_type_turbine_shares_when_storage_basis_is_missing(self) -> None:
        constraints = [
            {
                "country": "DE",
                "plant_type": "wr",
                "week": 1,
                "installed_turb_mw": 150.0,
                "installed_storage_mwh": 900.0,
            }
        ]
        current = {
            ("DE", "wr", "b1"): {"turb": 100.0, "storage": 0.0},
            ("DE", "wr", "b2"): {"turb": 50.0, "storage": 0.0},
        }
        profiles = build_country_plant_type_profiles(constraints, current)
        profile = profiles[("DE", "wr", "storage")]
        self.assertAlmostEqual(profile["shares"]["b1"], 2.0 / 3.0)
        self.assertAlmostEqual(profile["shares"]["b2"], 1.0 / 3.0)
        self.assertAlmostEqual(profile["allocated_total"], 900.0)
        self.assertAlmostEqual(profile["unallocated"], 0.0)

    def test_target_rows_report_hydro_without_site_as_unallocated(self) -> None:
        constraints = [
            {
                "country": "DE",
                "ref_year": 2030,
                "plant_type": plant_type,
                "technology": "open_loop",
                "week": 1,
                "installed_turb_mw": 60.0,
                "installed_storage_mwh": 0.0,
            }
            for plant_type in ("ror", "wr")
        ]
        current = {("DE", "ror", "b1"): {"turb": 30.0, "storage": 0.0}}
        rows, target, diag = build_target_rows(constraints, current, {"b1": BusMeta("b1", "DE", "DE")})

        self.assertEqual(target, {("DE", "ror", "open_loop", "b1"): {"turb": 60.0, "storage": 0.0}})
        self.assertEqual([row["bus"] for row in rows], ["b1"])
        unallocated = {row["plant_type"]: parse_float(row["unallocated_turb_mw"]) for row in diag}
        self.assertEqual(unallocated, {"ror": 0.0, "wr": 60.0})


if __name__ == "__main__":
    unittest.main()
