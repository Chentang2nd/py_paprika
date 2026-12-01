"""Core 1-nm integer DBU placement primitives, configs, rigid transforms, and PlaceHierDB."""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

from .gds_io import GdsCell, GdsPolygon, GdsText


@dataclass(frozen=True)
class Box:
    """Axis-aligned integer rectangle in 1-nm database units (DBU)."""

    xmin: int
    ymin: int
    xmax: int
    ymax: int

    def __post_init__(self) -> None:
        if self.xmin > self.xmax or self.ymin > self.ymax:
            object.__setattr__(self, "xmin", min(self.xmin, self.xmax))
            object.__setattr__(self, "xmax", max(self.xmin, self.xmax))
            object.__setattr__(self, "ymin", min(self.ymin, self.ymax))
            object.__setattr__(self, "ymax", max(self.ymin, self.ymax))

    @property
    def width(self) -> int:
        return self.xmax - self.xmin

    @property
    def height(self) -> int:
        return self.ymax - self.ymin

    @property
    def center(self) -> Tuple[int, int]:
        return ((self.xmin + self.xmax) // 2, (self.ymin + self.ymax) // 2)

    @property
    def center_f(self) -> Tuple[float, float]:
        return (0.5 * (self.xmin + self.xmax), 0.5 * (self.ymin + self.ymax))

    @property
    def area(self) -> int:
        return max(0, self.width) * max(0, self.height)

    def contains_point(self, x: int, y: int) -> bool:
        return self.xmin <= x <= self.xmax and self.ymin <= y <= self.ymax

    def contains_box(self, other: "Box") -> bool:
        return (
            self.xmin <= other.xmin
            and self.xmax >= other.xmax
            and self.ymin <= other.ymin
            and self.ymax >= other.ymax
        )

    def intersects(self, other: "Box", proper: bool = False) -> bool:
        """Return True if boxes touch/overlap (`proper=False`) or share positive area (`proper=True`)."""
        if proper:
            return (
                self.xmin < other.xmax
                and self.xmax > other.xmin
                and self.ymin < other.ymax
                and self.ymax > other.ymin
            )
        return (
            self.xmin <= other.xmax
            and self.xmax >= other.xmin
            and self.ymin <= other.ymax
            and self.ymax >= other.ymin
        )

    def overlap_area(self, other: "Box") -> int:
        ox = max(0, min(self.xmax, other.xmax) - max(self.xmin, other.xmin))
        oy = max(0, min(self.ymax, other.ymax) - max(self.ymin, other.ymin))
        return ox * oy

    def gap_xy(self, other: "Box") -> Tuple[int, int]:
        """Return non-negative `(dx, dy)` edge-to-edge separation; `(0, 0)` if touching/overlapping."""
        dx = max(0, other.xmin - self.xmax, self.xmin - other.xmax)
        dy = max(0, other.ymin - self.ymax, self.ymin - other.ymax)
        return (dx, dy)

    def euclidean_distance(self, other: "Box") -> float:
        dx, dy = self.gap_xy(other)
        if dx == 0:
            return float(dy)
        if dy == 0:
            return float(dx)
        return math.hypot(dx, dy)

    def expanded(self, dx: int, dy: Optional[int] = None) -> "Box":
        ey = dx if dy is None else dy
        return Box(self.xmin - dx, self.ymin - ey, self.xmax + dx, self.ymax + ey)

    def translated(self, dx: int, dy: int) -> "Box":
        return Box(self.xmin + dx, self.ymin + dy, self.xmax + dx, self.ymax + dy)

    def overlaps(self, other: "Box") -> bool:
        return self.intersects(other, proper=True)

    def touches_or_overlaps(self, other: "Box") -> bool:
        return self.intersects(other, proper=False)

    def union(self, other: "Box") -> "Box":
        return Box(
            min(self.xmin, other.xmin),
            min(self.ymin, other.ymin),
            max(self.xmax, other.xmax),
            max(self.ymax, other.ymax),
        )

    def to_list(self) -> List[int]:
        return [self.xmin, self.ymin, self.xmax, self.ymax]


@dataclass
class PlacementRules:
    """Technology rules normalized to integer 1-nm DBU (`lef.json`)."""

    unit_r: float = 0.001
    unit_n: int = 1000
    mfg_grid_nm: int = 5
    nw_od_nm: int = 160
    np_od_nm: int = 20
    od_w_nm: int = 80
    w_via_nm: int = 100
    sp_via_nm: int = 140
    en_via_nm: int = 70
    layer_map: Dict[str, int] = field(default_factory=dict)
    gds_to_layer: Dict[int, str] = field(default_factory=dict)
    layer_datatype: Dict[str, int] = field(default_factory=dict)
    min_width_nm: Dict[str, int] = field(default_factory=dict)
    spacing_nm: Dict[str, Dict[str, int]] = field(default_factory=dict)
    text_layers: List[int] = field(default_factory=lambda: [131, 132, 133, 134, 135, 136])
    pmos_models: List[str] = field(default_factory=lambda: ["pch"])
    nmos_models: List[str] = field(default_factory=lambda: ["nch"])
    cap_models: List[str] = field(default_factory=list)
    res_models: List[str] = field(default_factory=list)

    def snap(self, value: float | int) -> int:
        g = max(1, self.mfg_grid_nm)
        return int(round(float(value) / g)) * g

    def snap_up(self, value: float | int) -> int:
        g = max(1, self.mfg_grid_nm)
        return int(math.ceil(float(value) / g - 1e-9)) * g

    def snap_down(self, value: float | int) -> int:
        g = max(1, self.mfg_grid_nm)
        return int(math.floor(float(value) / g + 1e-9)) * g

    def is_pmos(self, model_name: str) -> bool:
        m = model_name.lower()
        return model_name in self.pmos_models or any(p.lower() == m for p in self.pmos_models) or "pch" in m

    def is_nmos(self, model_name: str) -> bool:
        m = model_name.lower()
        return model_name in self.nmos_models or any(n.lower() == m for n in self.nmos_models) or "nch" in m


@dataclass
class SharedConfig:
    """Shared PANDA SA & post-placement parameters (`allconfig.json`)."""

    sa_actions: List[int] = field(default_factory=lambda: [2, 4, 6, 7])
    sa_initial_T: float = 100.0
    sa_min_T: float = 0.3
    sa_cooling_rate: float = 0.3
    sa_moves_per_T_factor: int = 2
    sa_seed: int = 20
    symisland_is_vertical: bool = True
    guard_ring_margin: int = 2000
    route_magnitude: int = 200
    grid_step: int = 200
    big_grid_step: int = 1000
    wire_width: int = 240
    power_wire_width: int = 240
    min_spacing: int = 1500
    rlayer_min: str = "M1"
    rlayer_max: str = "M6"
    gnd_net: str = "VSS"
    io_nets: List[str] = field(default_factory=lambda: ["VDD", "VSS"])
    lvs_pins: List[str] = field(default_factory=list)
    technology_node: str = "T65"
    min_x: int = -30000
    min_y: int = -30000
    max_x: int = 60000
    max_y: int = 60000


@dataclass
class PlacePRConfig:
    """Analytical global placement & Augmented-Lagrangian parameters (`placepr.json`)."""

    maxIters: int = 200
    optimAlg: str = "Adam"
    adamLR: float = 200.0
    adamBeta1: float = 0.9
    adamBeta2: float = 0.999
    useLSEWL: bool = True
    useOverlap: bool = True
    useHier: bool = False
    useSym: bool = True
    useSSF: bool = False
    useCluster: bool = False
    useCollinear: bool = False
    useBoundary: bool = False
    useArray: bool = False
    useHierOVL: bool = False
    maxLambda: float = 30.0
    lambdaStrategy: str = "magical"
    softZeta: float = 0.98
    hardEta: float = 0.05
    thresOBJ: float = 1.0
    thresOVL: float = 0.05
    thresSYM: float = 0.05
    updateInterval: int = 3
    initWLGamma: float = 1.0
    initOVLGamma: float = 1.0
    ssStrategy: str = "linesearch"
    lsRule: str = "Armijo"
    initAlpha: float = 100.0
    multipAlpha: float = 0.5
    minAlpha: float = 0.1
    lsConst1: float = 0.8
    dspacing: int = 2000
    cspacing: int = 2000
    pmos_expansion: int = 160


@dataclass
class PCellTemplate:
    """Flattened physical PCell template loaded from `pcells/<subckt>__<inst>.gds`."""

    cell_name: str
    instance_name: str
    model_name: str
    raw_bbox: Box
    polygons: List[GdsPolygon]
    texts: List[GdsText]
    port_shapes_raw: Dict[str, List[Tuple[str, int, Box]]] = field(default_factory=dict)
    od_boxes_raw: List[Box] = field(default_factory=list)
    nw_boxes_raw: List[Box] = field(default_factory=list)

    @property
    def raw_width(self) -> int:
        return self.raw_bbox.width

    @property
    def raw_height(self) -> int:
        return self.raw_bbox.height


def transform_point_panda(
    x_raw: int,
    y_raw: int,
    raw_bbox: Box,
    placed_x: int,
    placed_y: int,
    rotate_time: int = 0,
    mirror_flag: int = 0,
) -> Tuple[int, int]:
    """Exact PANDA 2D rigid transformation verified against `double_tail_comparator.gp.gds`.

    1. Normalize raw PCell coordinates to `[0, W] x [0, H]` via `(u, v) = (x_raw - xmin, y_raw - ymin)`.
    2. Apply horizontal mirror if `mirror_flag == 1`: `u1 = W - u`, `v1 = v`.
    3. Apply clockwise rotation `rotate_time in {0, 90, 180, 270}` preserving lower-left `(0, 0)`:
       - `0`:   `(u2, v2) = (u1, v1)`
       - `90`:  `(u2, v2) = (v1, W - u1)`  (swaps physical dimensions to `(H, W)`)
       - `180`: `(u2, v2) = (W - u1, H - v1)`
       - `270`: `(u2, v2) = (H - v1, u1)`  (swaps physical dimensions to `(H, W)`)
    4. Translate by `(placed_x, placed_y)`.
    """
    w = raw_bbox.width
    h = raw_bbox.height
    u = x_raw - raw_bbox.xmin
    v = y_raw - raw_bbox.ymin
    u1 = (w - u) if mirror_flag else u
    v1 = v
    rot = int(rotate_time) % 360
    if rot == 0:
        u2, v2 = u1, v1
    elif rot == 90:
        u2, v2 = v1, w - u1
    elif rot == 180:
        u2, v2 = w - u1, h - v1
    elif rot == 270:
        u2, v2 = h - v1, u1
    else:
        raise ValueError(f"Unsupported rotate_time={rotate_time}; expected 0, 90, 180, or 270")
    return (placed_x + u2, placed_y + v2)


def transform_box_panda(
    box_raw: Box,
    raw_bbox: Box,
    placed_x: int,
    placed_y: int,
    rotate_time: int = 0,
    mirror_flag: int = 0,
) -> Box:
    p0 = transform_point_panda(box_raw.xmin, box_raw.ymin, raw_bbox, placed_x, placed_y, rotate_time, mirror_flag)
    p1 = transform_point_panda(box_raw.xmax, box_raw.ymax, raw_bbox, placed_x, placed_y, rotate_time, mirror_flag)
    return Box(min(p0[0], p1[0]), min(p0[1], p1[1]), max(p0[0], p1[0]), max(p0[1], p1[1]))


def transform_polygon_panda(
    poly: GdsPolygon,
    raw_bbox: Box,
    placed_x: int,
    placed_y: int,
    rotate_time: int = 0,
    mirror_flag: int = 0,
) -> GdsPolygon:
    pts = tuple(
        transform_point_panda(px, py, raw_bbox, placed_x, placed_y, rotate_time, mirror_flag)
        for px, py in poly.points
    )
    return GdsPolygon(layer=poly.layer, datatype=poly.datatype, points=pts)


def mirror_partner_orientation(
    rotate_time: int,
    mirror_flag: int,
    vertical_axis: bool = True,
) -> Tuple[int, int]:
    """Compute the exact reflected partner `(rotate_time, mirror_flag)` on $D_4$.

    Algebraic identity under `transform_point_panda` for EVERY raw point `(x_raw, y_raw)`:
    - Across a vertical mirror axis `x = axis_x` (`x_L + x_R + W_phys == 2 * axis_x`, `y_L == y_R`):
      `rot_R = (360 - rot_L) % 360`, `mir_R = 1 - mir_L`
      (fixes native PANDA's `90 <-> 90` Y-flip bug by mapping `90, mir=1 <-> 270, mir=0`).
    - Across a horizontal mirror axis `y = axis_y` (`x_B == x_T`, `y_B + y_T + H_phys == 2 * axis_y`):
      `rot_T = (180 - rot_B) % 360`, `mir_T = 1 - mir_B`.
    """
    rot = int(rotate_time) % 360
    mir = 1 if mirror_flag else 0
    if vertical_axis:
        return ((360 - rot) % 360, 1 - mir)
    return ((180 - rot) % 360, 1 - mir)


@dataclass
class PlacePin:
    """Logical device terminal pin (`<top>_<inst>_<term_idx>`) bound to PCell port boxes."""

    idx: int
    name: str
    net_name: str
    instance_name: str
    port_name: str
    term_index: int
    raw_boxes: List[Tuple[str, int, Box]] = field(default_factory=list)

    def offset_from_origin(self, inst: "PlaceInstance") -> Tuple[float, float]:
        """Exact pin centroid offset `(dx, dy)` relative to `(inst.x, inst.y)` under current orientation."""
        tmpl = inst.active_template()
        if tmpl is None or not self.raw_boxes:
            pw, ph = inst.physical_size()
            return (0.5 * pw, 0.5 * ph)
        cxs: List[float] = []
        cys: List[float] = []
        for _, _, rbox in self.raw_boxes:
            tbox = transform_box_panda(rbox, tmpl.raw_bbox, 0, 0, inst.rotate_time, inst.mirror_flag)
            cx, cy = tbox.center_f
            cxs.append(cx)
            cys.append(cy)
        return (sum(cxs) / len(cxs), sum(cys) / len(cys))

    def transformed_boxes(self, inst: "PlaceInstance") -> List[Tuple[str, int, Box]]:
        tmpl = inst.active_template()
        if tmpl is None:
            return []
        return [
            (
                lname,
                glayer,
                transform_box_panda(rbox, tmpl.raw_bbox, inst.x, inst.y, inst.rotate_time, inst.mirror_flag),
            )
            for lname, glayer, rbox in self.raw_boxes
        ]


@dataclass
class PlaceInstance:
    """Placeable device/subcircuit instance in `PlaceHierDB`."""

    idx: int  # 1-based Cell index matching PANDA HierDB
    hier_name: str
    instance_name: str
    subckt_name: str
    model_name: str
    ports_by_index: List[Tuple[str, str]]  # [(port_label, hier_net_name), ...]
    params: Dict[str, str] = field(default_factory=dict)
    x: int = 0
    y: int = 0
    rotate_time: int = 0
    mirror_flag: int = 0
    template: Optional[PCellTemplate] = None
    variants: List[PCellTemplate] = field(default_factory=list)
    variant_idx: int = 0
    pin_indices: List[int] = field(default_factory=list)
    fallback_width: int = 1650
    fallback_height: int = 980

    def active_template(self) -> Optional[PCellTemplate]:
        if self.variants and 0 <= self.variant_idx < len(self.variants):
            return self.variants[self.variant_idx]
        return self.template

    def physical_size(self) -> Tuple[int, int]:
        tmpl = self.active_template()
        rw = tmpl.raw_width if tmpl is not None else self.fallback_width
        rh = tmpl.raw_height if tmpl is not None else self.fallback_height
        rot = int(self.rotate_time) % 360
        if rot in (90, 270):
            return (rh, rw)
        return (rw, rh)

    @property
    def width(self) -> int:
        return self.physical_size()[0]

    @property
    def height(self) -> int:
        return self.physical_size()[1]

    def physical_bbox(self) -> Box:
        pw, ph = self.physical_size()
        return Box(self.x, self.y, self.x + pw, self.y + ph)

    @property
    def bbox(self) -> Box:
        return self.physical_bbox()

    def set_variant(self, idx: int, pins: Dict[int, PlacePin]) -> None:
        if not self.variants or idx < 0 or idx >= len(self.variants):
            return
        self.variant_idx = idx
        tmpl = self.variants[idx]
        self.template = tmpl
        for pidx in self.pin_indices:
            pin = pins[pidx]
            pin.raw_boxes = list(tmpl.port_shapes_raw.get(pin.port_name, []))

    def transformed_polygons(self) -> List[GdsPolygon]:
        tmpl = self.active_template()
        if tmpl is None:
            return []
        return [
            transform_polygon_panda(p, tmpl.raw_bbox, self.x, self.y, self.rotate_time, self.mirror_flag)
            for p in tmpl.polygons
        ]

    def transformed_texts(self) -> List[GdsText]:
        tmpl = self.active_template()
        if tmpl is None:
            return []
        return [
            GdsText(
                layer=t.layer,
                texttype=t.texttype,
                position=transform_point_panda(
                    t.position[0],
                    t.position[1],
                    tmpl.raw_bbox,
                    self.x,
                    self.y,
                    self.rotate_time,
                    self.mirror_flag,
                ),
                string=t.string,
            )
            for t in tmpl.texts
        ]

    def transformed_port_boxes(self) -> Dict[str, List[Tuple[str, int, Box]]]:
        tmpl = self.active_template()
        if tmpl is None:
            return {}
        out: Dict[str, List[Tuple[str, int, Box]]] = {}
        for plabel, items in tmpl.port_shapes_raw.items():
            out[plabel] = [
                (
                    lname,
                    glayer,
                    transform_box_panda(rbox, tmpl.raw_bbox, self.x, self.y, self.rotate_time, self.mirror_flag),
                )
                for lname, glayer, rbox in items
            ]
        return out

    def transformed_od_boxes(self) -> List[Box]:
        tmpl = self.active_template()
        if tmpl is None:
            return []
        return [
            transform_box_panda(b, tmpl.raw_bbox, self.x, self.y, self.rotate_time, self.mirror_flag)
            for b in tmpl.od_boxes_raw
        ]

    def transformed_nw_boxes(self) -> List[Box]:
        tmpl = self.active_template()
        if tmpl is None:
            return []
        return [
            transform_box_panda(b, tmpl.raw_bbox, self.x, self.y, self.rotate_time, self.mirror_flag)
            for b in tmpl.nw_boxes_raw
        ]


@dataclass
class PlaceNet:
    """Electrical net connecting `PlacePin` indices in `PlaceHierDB`."""

    name: str
    pin_indices: List[int] = field(default_factory=list)
    is_power: bool = False
    is_ground: bool = False
    is_io: bool = False
    is_external_port: bool = False


@dataclass
class SymmetryGroupSpec:
    """Single symmetry island specification from `multi_symmetric_group.json`."""

    group_name: str
    pairs: List[Tuple[str, str]] = field(default_factory=list)  # (left, right); left == right => self-sym
    normals: List[str] = field(default_factory=list)


@dataclass
class SubCktSpec:
    """Parsed SPICE `.subckt` specification."""

    name: str
    ports: List[str] = field(default_factory=list)
    instance_names: List[str] = field(default_factory=list)


@dataclass
class PlaceHierDB:
    """Complete hierarchical placement database for `py_paprika`."""

    top_cell: str
    rules: PlacementRules
    shared_cfg: SharedConfig
    place_cfg: PlacePRConfig
    subckts: Dict[str, SubCktSpec] = field(default_factory=dict)
    instances: Dict[str, PlaceInstance] = field(default_factory=dict)
    pins: Dict[int, PlacePin] = field(default_factory=dict)
    nets: Dict[str, PlaceNet] = field(default_factory=dict)
    symmetry_groups: List[SymmetryGroupSpec] = field(default_factory=list)
    symmetric_net_pairs: List[Tuple[str, str]] = field(default_factory=list)
    widen_nets: List[str] = field(default_factory=list)
    symmetry_axis_x: int = 3560
    symmetry_axis_y: int = 0
    post_place_polygons: List[GdsPolygon] = field(default_factory=list)
    nwell_boxes: List[Box] = field(default_factory=list)
    guard_ring_boxes: List[Box] = field(default_factory=list)
    power_stripe_boxes: Dict[str, Box] = field(default_factory=dict)
    post_place_metadata: Dict[str, object] = field(default_factory=dict)
    pr_validation: Dict[str, object] = field(default_factory=dict)

    def ordered_instances(self) -> List[PlaceInstance]:
        return sorted(self.instances.values(), key=lambda item: item.idx)

    def pmos_instances(self) -> List[PlaceInstance]:
        return [inst for inst in self.ordered_instances() if self.rules.is_pmos(inst.model_name)]

    def nmos_instances(self) -> List[PlaceInstance]:
        return [inst for inst in self.ordered_instances() if self.rules.is_nmos(inst.model_name)]

    def all_sym_pairs(self) -> List[Tuple[str, str]]:
        out: List[Tuple[str, str]] = []
        for sg in self.symmetry_groups:
            for a, b in sg.pairs:
                if a in self.instances and b in self.instances:
                    out.append((a, b))
        return out

    def compute_core_bbox(self) -> Box:
        insts = self.ordered_instances()
        if not insts:
            return Box(0, 0, 0, 0)
        boxes = [inst.physical_bbox() for inst in insts]
        return Box(
            min(b.xmin for b in boxes),
            min(b.ymin for b in boxes),
            max(b.xmax for b in boxes),
            max(b.ymax for b in boxes),
        )

    def compute_hpwl(self, include_io: bool = False) -> float:
        """Compute exact pin-centroid Half-Perimeter Wirelength (HPWL) in nm."""
        total = 0.0
        for net in self.nets.values():
            if not include_io and net.is_io:
                continue
            if len(net.pin_indices) < 2:
                continue
            xs: List[float] = []
            ys: List[float] = []
            for pidx in net.pin_indices:
                pin = self.pins[pidx]
                inst = self.instances[pin.instance_name]
                dx, dy = pin.offset_from_origin(inst)
                xs.append(inst.x + dx)
                ys.append(inst.y + dy)
            if len(xs) >= 2:
                total += (max(xs) - min(xs)) + (max(ys) - min(ys))
        return total

    def build_gp_cell(self) -> GdsCell:
        polys: List[GdsPolygon] = []
        for inst in self.ordered_instances():
            polys.extend(inst.transformed_polygons())
        return GdsCell(name=self.top_cell, polygons=polys, texts=[])

    def build_pp_cell(self) -> GdsCell:
        polys: List[GdsPolygon] = []
        for inst in self.ordered_instances():
            polys.extend(inst.transformed_polygons())
        polys.extend(self.post_place_polygons)
        return GdsCell(name=self.top_cell, polygons=polys, texts=[])
