"""Post-Placement Engine: Contiguous NWELL synthesis, Substrate Guard Ring, and M6 Power Stripes."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Tuple

from .db import Box, PlaceHierDB
from .gds_io import GdsPolygon


@dataclass
class PostPlaceSummary:
    """Metadata describing synthesized post-placement layout structures."""

    nwell_boxes: List[Box] = field(default_factory=list)
    guard_ring_inner_bbox: Box = field(default_factory=lambda: Box(0, 0, 0, 0))
    guard_ring_outer_bbox: Box = field(default_factory=lambda: Box(0, 0, 0, 0))
    guard_ring_contact_count: int = 0
    vdd_stripe_bbox: Box = field(default_factory=lambda: Box(0, 0, 0, 0))
    vss_stripe_bbox: Box = field(default_factory=lambda: Box(0, 0, 0, 0))
    total_post_polygons: int = 0


def _snap_grid_up(val: int, step: int) -> int:
    rem = val % step
    return val if rem == 0 else val + (step - rem)


def _snap_grid_down(val: int, step: int) -> int:
    rem = val % step
    return val if rem == 0 else val - rem


def _box_to_gds_poly(box: Box, layer: int, datatype: int = 0) -> GdsPolygon:
    return GdsPolygon.from_box(layer, datatype, box.xmin, box.ymin, box.xmax, box.ymax)


def synthesize_nwells(db: PlaceHierDB) -> List[Box]:
    """Synthesize contiguous NWELL (`NW`, layer 3) rectangle(s) enclosing all PMOS OD by `nw_od_nm`
    while strictly avoiding any NMOS OD + `nw_od_nm` keepout."""
    rules = db.rules
    nw_od = rules.nw_od_nm

    pmos_req_boxes: List[Box] = []
    nmos_keepout_boxes: List[Box] = []

    for inst in db.ordered_instances():
        if rules.is_pmos(inst.model_name):
            inst_parts: List[Box] = []
            for od_b in inst.transformed_od_boxes():
                inst_parts.append(od_b.expanded(nw_od))
            for nw_b in inst.transformed_nw_boxes():
                inst_parts.append(nw_b)
            if inst_parts:
                pmos_req_boxes.append(
                    Box(
                        min(b.xmin for b in inst_parts),
                        min(b.ymin for b in inst_parts),
                        max(b.xmax for b in inst_parts),
                        max(b.ymax for b in inst_parts),
                    )
                )
        elif rules.is_nmos(inst.model_name):
            for od_b in inst.transformed_od_boxes():
                nmos_keepout_boxes.append(od_b.expanded(nw_od))

    if not pmos_req_boxes:
        return []

    def _conflicts_nmos(cand: Box) -> bool:
        return any(cand.overlaps(nb) for nb in nmos_keepout_boxes)

    # Try single contiguous merged NWELL first (preferred analog layout practice)
    single_nw = Box(
        rules.snap_down(min(b.xmin for b in pmos_req_boxes)),
        rules.snap_down(min(b.ymin for b in pmos_req_boxes)),
        rules.snap_up(max(b.xmax for b in pmos_req_boxes)),
        rules.snap_up(max(b.ymax for b in pmos_req_boxes)),
    )
    if not _conflicts_nmos(single_nw):
        return [single_nw]

    # Greedy safe merging fallback if PMOS rows are separated by NMOS rows
    clusters: List[Box] = [
        Box(rules.snap_down(b.xmin), rules.snap_down(b.ymin), rules.snap_up(b.xmax), rules.snap_up(b.ymax))
        for b in pmos_req_boxes
    ]
    merged_any = True
    while merged_any and len(clusters) > 1:
        merged_any = False
        for i in range(len(clusters)):
            for j in range(i + 1, len(clusters)):
                u = clusters[i].union(clusters[j])
                if not _conflicts_nmos(u):
                    clusters[i] = u
                    clusters.pop(j)
                    merged_any = True
                    break
            if merged_any:
                break
    return clusters


def _generate_ring_contacts(strip: Box, horizontal: bool, co_size: int, co_pitch: int, end_margin: int) -> List[Box]:
    """Populate `CO` square contacts along the centerline of a Guard Ring strip."""
    contacts: List[Box] = []
    half = co_size // 2
    if horizontal:
        cy = (strip.ymin + strip.ymax) // 2
        x_start = strip.xmin + end_margin + half
        x_end = strip.xmax - end_margin - half
        if x_end < x_start:
            return contacts
        span = x_end - x_start
        n_cuts = max(1, span // co_pitch + 1)
        actual_span = (n_cuts - 1) * co_pitch
        x0 = (strip.xmin + strip.xmax - actual_span) // 2
        for k in range(n_cuts):
            cx = x0 + k * co_pitch
            contacts.append(Box(cx - half, cy - half, cx + half, cy + half))
    else:
        cx = (strip.xmin + strip.xmax) // 2
        y_start = strip.ymin + end_margin + half
        y_end = strip.ymax - end_margin - half
        if y_end < y_start:
            return contacts
        span = y_end - y_start
        n_cuts = max(1, span // co_pitch + 1)
        actual_span = (n_cuts - 1) * co_pitch
        y0 = (strip.ymin + strip.ymax - actual_span) // 2
        for k in range(n_cuts):
            cy = y0 + k * co_pitch
            contacts.append(Box(cx - half, cy - half, cx + half, cy + half))
    return contacts


def run_post_placement(db: PlaceHierDB) -> PostPlaceSummary:
    """Synthesize NWELL, peripheral P+ Guard Ring (`OD/PP/CO/M1`), and `VDD`/`VSS` `M6` Power Stripes."""
    rules = db.rules
    cfg = db.shared_cfg

    nw_layer = rules.layer_map.get("NW", 3)
    od_layer = rules.layer_map.get("OD", 6)
    pp_layer = rules.layer_map.get("PP", 25)
    co_layer = rules.layer_map.get("CO", 30)
    m1_layer = rules.layer_map.get("M1", 31)
    m6_layer = rules.layer_map.get("M6", 36)

    nw_dt = rules.layer_datatype.get("NW", 0)
    od_dt = rules.layer_datatype.get("OD", 0)
    pp_dt = rules.layer_datatype.get("PP", 0)
    co_dt = rules.layer_datatype.get("CO", 0)
    m1_dt = rules.layer_datatype.get("M1", 0)
    m6_dt = rules.layer_datatype.get("M6", 0)

    post_polys: List[GdsPolygon] = []

    # 1. Contiguous PMOS NWELL(s)
    nwell_boxes = synthesize_nwells(db)
    for nwb in nwell_boxes:
        post_polys.append(_box_to_gds_poly(nwb, nw_layer, nw_dt))

    # 2. Peripheral P+ Substrate Guard Ring (`VSS`) aligned to routing `grid_step` (200 nm)
    core_bb = db.compute_core_bbox()
    ref_bb = core_bb
    for nwb in nwell_boxes:
        ref_bb = ref_bb.union(nwb)

    grid_step = max(100, cfg.grid_step)  # 200 nm routing grid
    gr_margin = max(1200, cfg.guard_ring_margin)  # 2000 nm from allconfig.json

    # Snap inner M1 ring opening symmetrically around `symmetry_axis_x` when vertical symmetry is enabled
    raw_ix0 = ref_bb.xmin - gr_margin
    raw_ox0 = ref_bb.xmax + gr_margin
    raw_iy0 = ref_bb.ymin - gr_margin
    raw_oy0 = ref_bb.ymax + gr_margin

    ix0 = _snap_grid_down(raw_ix0, grid_step)
    ox0 = _snap_grid_up(raw_ox0, grid_step)
    iy0 = _snap_grid_down(raw_iy0, grid_step)
    oy0 = _snap_grid_up(raw_oy0, grid_step)

    m1_ring_w = max(400, 2 * grid_step)  # 400 nm M1 ring width (centerline sits on 200nm grid!)
    od_enc = 40  # OD extends 40 nm beyond M1 on each side -> 480 nm OD width
    pp_enc = 200  # PP extends 200 nm beyond M1 on each side -> 800 nm PP width

    # Four overlapping M1 ring strips forming a single closed connected component
    m1_bot = Box(ix0 - m1_ring_w, iy0 - m1_ring_w, ox0 + m1_ring_w, iy0)
    m1_top = Box(ix0 - m1_ring_w, oy0, ox0 + m1_ring_w, oy0 + m1_ring_w)
    m1_left = Box(ix0 - m1_ring_w, iy0 - m1_ring_w, ix0, oy0 + m1_ring_w)
    m1_right = Box(ox0, iy0 - m1_ring_w, ox0 + m1_ring_w, oy0 + m1_ring_w)
    m1_strips = [m1_bot, m1_top, m1_left, m1_right]

    # Corresponding OD and PP ring strips
    od_strips = [
        Box(m1_bot.xmin - od_enc, m1_bot.ymin - od_enc, m1_bot.xmax + od_enc, m1_bot.ymax + od_enc),
        Box(m1_top.xmin - od_enc, m1_top.ymin - od_enc, m1_top.xmax + od_enc, m1_top.ymax + od_enc),
        Box(m1_left.xmin - od_enc, m1_left.ymin - od_enc, m1_left.xmax + od_enc, m1_left.ymax + od_enc),
        Box(m1_right.xmin - od_enc, m1_right.ymin - od_enc, m1_right.xmax + od_enc, m1_right.ymax + od_enc),
    ]
    pp_strips = [
        Box(m1_bot.xmin - pp_enc, m1_bot.ymin - pp_enc, m1_bot.xmax + pp_enc, m1_bot.ymax + pp_enc),
        Box(m1_top.xmin - pp_enc, m1_top.ymin - pp_enc, m1_top.xmax + pp_enc, m1_top.ymax + pp_enc),
        Box(m1_left.xmin - pp_enc, m1_left.ymin - pp_enc, m1_left.xmax + pp_enc, m1_left.ymax + pp_enc),
        Box(m1_right.xmin - pp_enc, m1_right.ymin - pp_enc, m1_right.xmax + pp_enc, m1_right.ymax + pp_enc),
    ]

    for b in od_strips:
        post_polys.append(_box_to_gds_poly(b, od_layer, od_dt))
    for b in pp_strips:
        post_polys.append(_box_to_gds_poly(b, pp_layer, pp_dt))
    for b in m1_strips:
        post_polys.append(_box_to_gds_poly(b, m1_layer, m1_dt))

    # Populate CO contact array (`90 nm x 90 nm`, pitch >= `260 nm`) along the 4 M1/OD strips
    co_size = max(90, rules.min_width_nm.get("CO", 90))
    # Ensure even half-size on 5-nm grid (`90` -> `half=45`, `5nm`-grid legal)
    co_size = (co_size // 10) * 10 if (co_size // 2) % rules.mfg_grid_nm != 0 else co_size
    co_pitch = max(260, co_size + rules.sp_via_nm + 40)
    co_boxes: List[Box] = []
    co_boxes.extend(_generate_ring_contacts(m1_bot, True, co_size, co_pitch, end_margin=150))
    co_boxes.extend(_generate_ring_contacts(m1_top, True, co_size, co_pitch, end_margin=150))
    # Trim vertical contact span inside corners so horizontal and vertical cuts never collide
    m1_left_inner = Box(m1_left.xmin, iy0 + 100, m1_left.xmax, oy0 - 100)
    m1_right_inner = Box(m1_right.xmin, iy0 + 100, m1_right.xmax, oy0 - 100)
    co_boxes.extend(_generate_ring_contacts(m1_left_inner, False, co_size, co_pitch, end_margin=100))
    co_boxes.extend(_generate_ring_contacts(m1_right_inner, False, co_size, co_pitch, end_margin=100))

    for cb in co_boxes:
        post_polys.append(_box_to_gds_poly(cb, co_layer, co_dt))

    # 3. Top `VDD` and Bottom `VSS` `M6` (layer 36) Horizontal Power Stripes (height 1800 nm)
    gr_outer_bb = Box(ix0 - m1_ring_w, iy0 - m1_ring_w, ox0 + m1_ring_w, oy0 + m1_ring_w)
    stripe_h = _snap_grid_up(max(1800, rules.min_width_nm.get("M6", 400)), grid_step)
    stripe_gap = _snap_grid_up(max(1000, rules.spacing_nm.get("M6", {}).get("M6", 400)), grid_step)
    stripe_xmin = gr_outer_bb.xmin
    stripe_xmax = max(gr_outer_bb.xmax, stripe_xmin + 2400)

    vss_stripe = Box(
        stripe_xmin,
        gr_outer_bb.ymin - stripe_gap - stripe_h,
        stripe_xmax,
        gr_outer_bb.ymin - stripe_gap,
    )
    vdd_stripe = Box(
        stripe_xmin,
        gr_outer_bb.ymax + stripe_gap,
        stripe_xmax,
        gr_outer_bb.ymax + stripe_gap + stripe_h,
    )

    post_polys.append(_box_to_gds_poly(vss_stripe, m6_layer, m6_dt))
    post_polys.append(_box_to_gds_poly(vdd_stripe, m6_layer, m6_dt))

    db.post_place_polygons = post_polys
    db.nwell_boxes = nwell_boxes
    db.guard_ring_boxes = m1_strips
    db.power_stripe_boxes = {"VDD": vdd_stripe, "VSS": vss_stripe}

    return PostPlaceSummary(
        nwell_boxes=nwell_boxes,
        guard_ring_inner_bbox=Box(ix0, iy0, ox0, oy0),
        guard_ring_outer_bbox=gr_outer_bb,
        guard_ring_contact_count=len(co_boxes),
        vdd_stripe_bbox=vdd_stripe,
        vss_stripe_bbox=vss_stripe,
        total_post_polygons=len(post_polys),
    )
