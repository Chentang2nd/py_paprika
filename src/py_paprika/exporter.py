"""Exporters for `gp.json`, `<top>.gp.gds`, `db_size_information.json`, `pp.json`, `<top>.pp.gds`, and `placement_summary.json`."""

from __future__ import annotations

import json
from dataclasses import asdict
from pathlib import Path
from typing import Any, Dict, List, Optional

from .analytical_placer import AnalyticalPlacementReport
from .db import Box, PlaceHierDB
from .gds_io import GdsCell, GdsLibrary, GdsPolygon, GdsText, write_gds
from .post_place import PostPlaceSummary
from .sa_placer import SAPlacementReport
from .verifier import PlacementVerificationReport


def build_gp_gds_library(db: PlaceHierDB) -> GdsLibrary:
    """Build `<top>.gp.gds` library containing placed, transformed device polygons in lexicographical order."""
    polys: List[GdsPolygon] = []
    texts: List[GdsText] = []
    for inst in db.ordered_instances():
        polys.extend(inst.transformed_polygons())
        texts.extend(inst.transformed_texts())
    cell = GdsCell(name=db.top_cell, polygons=polys, texts=texts)
    return GdsLibrary(
        name=f"{db.top_cell}_LIB",
        user_units_per_dbu=db.rules.unit_r,
        meters_per_dbu=1e-9,
        cells={db.top_cell: cell},
    )


def build_pp_gds_library(db: PlaceHierDB) -> GdsLibrary:
    """Build `<top>.pp.gds` library: exact placed device polygons FIRST, followed by `post_place_polygons`."""
    polys: List[GdsPolygon] = []
    texts: List[GdsText] = []
    for inst in db.ordered_instances():
        polys.extend(inst.transformed_polygons())
        texts.extend(inst.transformed_texts())
    polys.extend(db.post_place_polygons)
    cell = GdsCell(name=db.top_cell, polygons=polys, texts=texts)
    return GdsLibrary(
        name=f"{db.top_cell}_LIB",
        user_units_per_dbu=db.rules.unit_r,
        meters_per_dbu=1e-9,
        cells={db.top_cell: cell},
    )


def export_db_size_information(db: PlaceHierDB, out_path: str | Path) -> Dict[str, Any]:
    """Write `db_size_information.json` fully compatible with BOTH `py_sageroute` and `PANDA/route.py`."""
    top_map: Dict[str, Dict[str, int]] = {}
    cells_list: List[Dict[str, Any]] = []
    for inst in db.ordered_instances():
        rec = {
            "x": int(inst.x),
            "y": int(inst.y),
            "width": int(inst.width),
            "height": int(inst.height),
            "rotate_time": int(inst.rotate_time),
            "mirror_flag": int(inst.mirror_flag),
        }
        top_map[inst.instance_name] = rec
        cells_list.append(
            {
                "idx": inst.idx,
                "inst_name": inst.instance_name,
                "hier_name": inst.hier_name,
                "model_name": inst.model_name,
                **rec,
            }
        )

    payload: Dict[str, Any] = {
        "top_cell": db.top_cell,
        "symmetry_axis_x": int(db.symmetry_axis_x),
        db.top_cell: top_map,
        "cells": cells_list,
    }
    p = Path(out_path)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return payload


def export_gp_json(db: PlaceHierDB, hpwl_nm: int, out_path: str | Path) -> Dict[str, Any]:
    """Write `gp.json` recording global-placed & legalized device coordinates."""
    core_bb = db.compute_core_bbox()
    payload: Dict[str, Any] = {
        "top_cell": db.top_cell,
        "symmetry_axis_x": int(db.symmetry_axis_x),
        "core_bbox_nm": [core_bb.xmin, core_bb.ymin, core_bb.xmax, core_bb.ymax],
        "core_width_nm": core_bb.width,
        "core_height_nm": core_bb.height,
        "core_area_um2": round(core_bb.area / 1e6, 4),
        "hpwl_nm": int(hpwl_nm),
        "instances": {
            inst.instance_name: {
                "x": inst.x,
                "y": inst.y,
                "width": inst.width,
                "height": inst.height,
                "rotate_time": inst.rotate_time,
                "mirror_flag": inst.mirror_flag,
                "model": inst.model_name,
            }
            for inst in db.ordered_instances()
        },
    }
    p = Path(out_path)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return payload


def export_pp_json(db: PlaceHierDB, pp_summary: PostPlaceSummary, out_path: str | Path) -> Dict[str, Any]:
    """Write `pp.json` recording synthesized NWELLs, Guard Ring, and Power Stripes."""
    def _b(box: Box) -> List[int]:
        return [box.xmin, box.ymin, box.xmax, box.ymax]

    payload: Dict[str, Any] = {
        "top_cell": db.top_cell,
        "nwell_boxes_nm": [_b(b) for b in pp_summary.nwell_boxes],
        "guard_ring_inner_bbox_nm": _b(pp_summary.guard_ring_inner_bbox),
        "guard_ring_outer_bbox_nm": _b(pp_summary.guard_ring_outer_bbox),
        "guard_ring_contact_count": pp_summary.guard_ring_contact_count,
        "vdd_stripe_bbox_nm": _b(pp_summary.vdd_stripe_bbox),
        "vss_stripe_bbox_nm": _b(pp_summary.vss_stripe_bbox),
        "total_post_polygons": pp_summary.total_post_polygons,
    }
    p = Path(out_path)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return payload


def export_all_artifacts(
    *,
    db: PlaceHierDB,
    output_dir: str | Path,
    mode: str,
    channel_spacing_nm: int,
    hpwl_nm: int,
    pp_summary: PostPlaceSummary,
    sa_report: Optional[SAPlacementReport],
    analytical_report: Optional[AnalyticalPlacementReport],
    runtime_sec: float,
    verify_fn: Any,
) -> Dict[str, Any]:
    """Write all GDSII and JSON placement artifacts, run independent verification, and emit `placement_summary.json`."""
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)

    gp_gds_path = out / f"{db.top_cell}.gp.gds"
    pp_gds_path = out / f"{db.top_cell}.pp.gds"
    gp_json_path = out / "gp.json"
    pp_json_path = out / "pp.json"
    db_size_path = out / "db_size_information.json"
    summary_path = out / "placement_summary.json"

    write_gds(build_gp_gds_library(db), gp_gds_path)
    write_gds(build_pp_gds_library(db), pp_gds_path)
    export_gp_json(db, hpwl_nm, gp_json_path)
    export_pp_json(db, pp_summary, pp_json_path)
    export_db_size_information(db, db_size_path)

    ver_report: PlacementVerificationReport = verify_fn(db, gp_gds_path, pp_gds_path)
    core_bb = db.compute_core_bbox()

    summary: Dict[str, Any] = {
        "engine": "py_paprika",
        "version": "0.1.0",
        "top_cell": db.top_cell,
        "mode": mode,
        "channel_spacing_nm": channel_spacing_nm,
        "total_instances": ver_report.total_instances,
        "placed_instances": ver_report.placed_instances,
        "symmetry_axis_x_nm": db.symmetry_axis_x,
        "core_bbox_nm": [core_bb.xmin, core_bb.ymin, core_bb.xmax, core_bb.ymax],
        "core_width_nm": core_bb.width,
        "core_height_nm": core_bb.height,
        "core_area_um2": round(core_bb.area / 1e6, 4),
        "hpwl_nm": int(hpwl_nm),
        "hpwl_um": round(hpwl_nm / 1e3, 3),
        "pr_validation": db.pr_validation,
        "sa_report": asdict(sa_report) if sa_report is not None else None,
        "analytical_report": asdict(analytical_report) if analytical_report is not None else None,
        "post_placement": {
            "nwell_count": len(pp_summary.nwell_boxes),
            "guard_ring_contacts": pp_summary.guard_ring_contact_count,
            "total_post_polygons": pp_summary.total_post_polygons,
        },
        "verification": ver_report.to_dict(),
        "artifacts": {
            "gp_gds": str(gp_gds_path),
            "pp_gds": str(pp_gds_path),
            "gp_json": str(gp_json_path),
            "pp_json": str(pp_json_path),
            "db_size_information_json": str(db_size_path),
        },
        "runtime_sec": round(runtime_sec, 4),
    }
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary
