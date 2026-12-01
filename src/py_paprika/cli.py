"""Command-line interface and programmatic pipeline runner for `py_paprika`."""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path
from typing import Any, Dict, Optional, Sequence

from .analytical_placer import AnalyticalPlacementReport, AnalyticalPlacer
from .exporter import export_all_artifacts
from .hb_tree import HBStarTree
from .parsers import build_place_hierdb
from .post_place import run_post_placement
from .sa_placer import SAPlacementReport, SAPlacer
from .verifier import verify_placement_gds


def run_placement_pipeline(
    *,
    tech_json: str | Path,
    config_json: str | Path,
    netlist: str | Path,
    cell_gds_dir: str | Path,
    output_dir: str | Path,
    top_cell: Optional[str] = None,
    placepr_json: Optional[str | Path] = None,
    multi_sym_json: Optional[str | Path] = None,
    symmetry_json: Optional[str | Path] = None,
    sym_net_json: Optional[str | Path] = None,
    stdcell_json: Optional[str | Path] = None,
    mode: str = "hybrid",
    channel_spacing_nm: int = 800,
    seed: Optional[int] = None,
) -> Dict[str, Any]:
    """Execute full `py_paprika` placement + legalization + post-placement + GDSII verification pipeline."""
    t0 = time.perf_counter()

    db = build_place_hierdb(
        tech_json=tech_json,
        config_json=config_json,
        netlist=netlist,
        cell_gds_dir=cell_gds_dir,
        top_cell=top_cell,
        placepr_json=placepr_json,
        multi_sym_json=multi_sym_json,
        symmetry_json=symmetry_json,
        sym_net_json=sym_net_json,
        stdcell_json=stdcell_json,
    )

    hb_tree = HBStarTree(db, channel_spacing_nm=channel_spacing_nm, origin_nm=1000)
    sa_report: Optional[SAPlacementReport] = None
    analytical_report: Optional[AnalyticalPlacementReport] = None

    mode_norm = mode.strip().lower()
    if mode_norm not in ("hybrid", "sa", "analytical"):
        raise ValueError(f"Unsupported placement mode '{mode}'; choose from 'hybrid', 'sa', 'analytical'")

    if mode_norm in ("sa", "hybrid"):
        sa_placer = SAPlacer(db, hb_tree, seed=seed)
        sa_report = sa_placer.run()

    if mode_norm in ("analytical", "hybrid"):
        # Capture SA legal snapshot in hybrid mode so we keep whichever legal solution yields superior HPWL+Area
        sa_snap = hb_tree.snapshot() if mode_norm == "hybrid" else None
        sa_hpwl = sa_report.best_hpwl_nm if sa_report is not None else None
        sa_area = sa_report.best_area_um2 if sa_report is not None else None

        an_placer = AnalyticalPlacer(db, channel_spacing_nm=channel_spacing_nm, origin_nm=1000)
        analytical_report = an_placer.run(initialize_spread=(mode_norm == "analytical"))

        if mode_norm == "hybrid" and sa_snap is not None and sa_hpwl is not None and sa_area is not None:
            # Compare composite quality between SA-packed legal state and Analytical-legalized state
            an_hpwl = analytical_report.legalized_hpwl_nm
            an_area = analytical_report.legalized_area_um2
            sa_score = (sa_hpwl / max(1.0, float(an_hpwl))) * 0.65 + (sa_area / max(1e-3, an_area)) * 0.35
            if sa_score < 0.98 and sa_placer.compute_well_violation_nm2() == 0:
                hb_tree.restore(sa_snap)
                hb_tree.pack()

    # Compute final exact HPWL
    final_hpwl = SAPlacer(db, hb_tree, seed=seed).compute_hpwl_nm() if db.instances else 0

    # Run post-placement synthesis (NWELL, Guard Ring, VDD/VSS M6 stripes)
    pp_summary = run_post_placement(db)
    runtime_sec = time.perf_counter() - t0

    summary = export_all_artifacts(
        db=db,
        output_dir=output_dir,
        mode=mode_norm,
        channel_spacing_nm=channel_spacing_nm,
        hpwl_nm=final_hpwl,
        pp_summary=pp_summary,
        sa_report=sa_report,
        analytical_report=analytical_report,
        runtime_sec=runtime_sec,
        verify_fn=verify_placement_gds,
    )
    return summary


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="py-paprika",
        description="Standalone Python reproduction of PANDA's Paprika analog placement backend.",
    )
    parser.add_argument("--techfile", "--tech_json", dest="tech_json", required=True, help="Path to lef.json")
    parser.add_argument("--paramfile", "--config_json", dest="config_json", required=True, help="Path to allconfig.json")
    parser.add_argument("--netlist", dest="netlist", required=True, help="Path to SPICE netlist (.sp)")
    parser.add_argument("--pcelldir", "--cell_gds_dir", dest="cell_gds_dir", required=True, help="Directory of PCell .gds files")
    parser.add_argument("--result", "--output_dir", dest="output_dir", required=True, help="Output directory for GDS/JSON artifacts")
    parser.add_argument("--top_cell", "--top-cell", dest="top_cell", default=None, help="Top subcircuit name (auto-inferred if omitted)")
    parser.add_argument("--placepr", "--placepr_json", dest="placepr_json", default=None, help="Path to placepr.json")
    parser.add_argument("--multi_sym", "--multi_sym_json", dest="multi_sym_json", default=None, help="Path to multi_symmetric_group.json")
    parser.add_argument("--sym", "--symmetry_json", dest="symmetry_json", default=None, help="Optional path to symmetry.json")
    parser.add_argument("--sym_net", "--sym_net_json", dest="sym_net_json", default=None, help="Optional path to symmetric_net.json")
    parser.add_argument("--stdcell", "--stdcell_json", dest="stdcell_json", default=None, help="Optional path to stdcell.json")
    parser.add_argument(
        "--mode",
        choices=["hybrid", "sa", "analytical"],
        default="hybrid",
        help="Placement algorithm mode (default: hybrid = HB*-Tree SA + MAGICAL Analytical + Legalize)",
    )
    parser.add_argument(
        "--channel-spacing-nm",
        "--channel_spacing_nm",
        dest="channel_spacing_nm",
        type=int,
        default=800,
        help="Minimum inter-device routing channel spacing in nm (default: 800)",
    )
    parser.add_argument("--seed", type=int, default=None, help="Override SA random seed")
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)

    summary = run_placement_pipeline(
        tech_json=args.tech_json,
        config_json=args.config_json,
        netlist=args.netlist,
        cell_gds_dir=args.cell_gds_dir,
        output_dir=args.output_dir,
        top_cell=args.top_cell,
        placepr_json=args.placepr_json,
        multi_sym_json=args.multi_sym_json,
        symmetry_json=args.symmetry_json,
        sym_net_json=args.sym_net_json,
        stdcell_json=args.stdcell_json,
        mode=args.mode,
        channel_spacing_nm=args.channel_spacing_nm,
        seed=args.seed,
    )

    ver = summary["verification"]
    print(
        f"[py-paprika] top={summary['top_cell']} mode={summary['mode']} "
        f"placed={summary['placed_instances']}/{summary['total_instances']} "
        f"bbox={summary['core_width_nm']}x{summary['core_height_nm']}nm "
        f"area={summary['core_area_um2']}um^2 hpwl={summary['hpwl_um']}um "
        f"time={summary['runtime_sec']}s"
    )
    print(
        f"[py-paprika] verify: zero_overlaps={ver['zero_device_overlaps']} "
        f"sym_mirrored={ver['all_sym_pairs_mirrored']} "
        f"(pairs={ver['symmetric_pairs_passed']}/{ver['symmetric_pairs_checked']}, "
        f"max_port_err={ver['max_sym_port_error_nm']}nm) "
        f"well_legal={ver['well_separation_legal']} "
        f"zero_shorts_drc={ver['zero_pin_shorts_or_drc']} "
        f"endlib={ver['gp_gds_audit']['valid_endlib']}/{ver['pp_gds_audit']['valid_endlib']}"
    )
    ok = (
        ver["placed_instances"] == ver["total_instances"]
        and ver["zero_device_overlaps"]
        and ver["all_sym_pairs_mirrored"]
        and ver["well_separation_legal"]
        and ver["zero_pin_shorts_or_drc"]
        and ver["gp_gds_audit"]["valid_endlib"]
        and ver["pp_gds_audit"]["valid_endlib"]
    )
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
