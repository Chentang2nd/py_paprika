"""Simulated Annealing Placer (`SAPlace`) over `HB*-Tree` & Symmetry Islands.

Implements all 9 native `Paprika` perturbation actions (`0..8`) documented in `SA_ACTIONS.md`,
including defensive empty-pool guards for `0 (swap_external)` and `1 (move_external)` so all-grouped
circuits never dereference an empty `external_nodes_index_`.
"""

from __future__ import annotations

import math
import random
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

from .db import Box, PlaceHierDB, mirror_partner_orientation
from .hb_tree import CONTOUR_BOTTOM, CONTOUR_LEFT, CONTOUR_RIGHT, CONTOUR_TOP, HBStarTree, SymmetryIsland

ACTION_NAMES: Dict[int, str] = {
    0: "swap_external",
    1: "move_external",
    2: "swap_island",
    3: "move_island",
    4: "rerote",
    5: "resize",
    6: "swap_hierarchy",
    7: "swap_island_normal",
    8: "move_island_normal",
}


@dataclass
class SAPlacementReport:
    """Telemetry from `SAPlace.run()`."""

    initial_cost: float
    best_cost: float
    initial_hpwl_nm: int
    best_hpwl_nm: int
    best_area_um2: float
    temperature_steps: int
    total_moves: int
    accepted_moves: int
    noop_moves: int
    action_attempts: Dict[str, int] = field(default_factory=dict)
    action_accepts: Dict[str, int] = field(default_factory=dict)


class SAPlacer:
    """Simulated Annealing engine operating on `HBStarTree`."""

    def __init__(
        self,
        db: PlaceHierDB,
        hb_tree: HBStarTree,
        seed: Optional[int] = None,
        actions: Optional[Sequence[int]] = None,
    ) -> None:
        self.db = db
        self.hb_tree = hb_tree
        cfg = db.shared_cfg
        self.seed = cfg.sa_seed if seed is None else int(seed)
        self.rng = random.Random(self.seed)
        raw_actions = list(cfg.sa_actions) if actions is None else [int(a) for a in actions]
        self.actions: List[int] = [a for a in raw_actions if a in ACTION_NAMES] or [2, 4, 6, 7]

        # Reference normalization constants computed on initial packing
        self.hb_tree.pack()
        init_bb = self.db.compute_core_bbox()
        self._norm_area = max(1.0, float(init_bb.area))
        self._norm_hpwl = max(1.0, float(self.compute_hpwl_nm()))

    def compute_hpwl_nm(self) -> int:
        """Compute exact port-shape-aware Half-Perimeter Wirelength (`HPWL`) across signal nets."""
        inst_port_centers: Dict[Tuple[str, str], Tuple[int, int]] = {}
        for iname, inst in self.db.instances.items():
            pboxes = inst.transformed_port_boxes()
            icx, icy = inst.bbox.center
            for plabel, _ in inst.ports_by_index:
                shapes = pboxes.get(plabel, [])
                if shapes:
                    xs = [s[2].center[0] for s in shapes]
                    ys = [s[2].center[1] for s in shapes]
                    inst_port_centers[(iname, plabel)] = (sum(xs) // len(xs), sum(ys) // len(ys))
                else:
                    inst_port_centers[(iname, plabel)] = (icx, icy)

        total_hpwl = 0
        for net in self.db.nets.values():
            if net.is_power or net.is_ground:
                continue
            if len(net.pin_indices) < 2:
                continue
            xs: List[int] = []
            ys: List[int] = []
            for pidx in net.pin_indices:
                pin = self.db.pins[pidx]
                px, py = inst_port_centers[(pin.instance_name, pin.port_name)]
                xs.append(px)
                ys.append(py)
            total_hpwl += (max(xs) - min(xs)) + (max(ys) - min(ys))
        return total_hpwl

    def compute_well_violation_nm2(self) -> int:
        """Measure any NMOS OD intersection with the contiguous PMOS NWELL bounding box."""
        nw_od = self.db.rules.nw_od_nm
        pmos_boxes: List[Box] = []
        nmos_od_boxes: List[Box] = []
        for inst in self.db.instances.values():
            if self.db.rules.is_pmos(inst.model_name):
                ods = inst.transformed_od_boxes()
                nws = inst.transformed_nw_boxes()
                for b in ods:
                    pmos_boxes.append(b.expanded(nw_od))
                for b in nws:
                    pmos_boxes.append(b)
            elif self.db.rules.is_nmos(inst.model_name):
                nmos_od_boxes.extend(inst.transformed_od_boxes())

        if not pmos_boxes or not nmos_od_boxes:
            return 0
        merged_nw = Box(
            min(b.xmin for b in pmos_boxes),
            min(b.ymin for b in pmos_boxes),
            max(b.xmax for b in pmos_boxes),
            max(b.ymax for b in pmos_boxes),
        )
        viol = 0
        for nb in nmos_od_boxes:
            viol += merged_nw.overlap_area(nb)
        return viol

    def compute_rail_affinity_penalty(self) -> float:
        """Encourage PMOS devices toward upper VDD stripe and NMOS devices toward lower VSS stripe."""
        bb = self.db.compute_core_bbox()
        span_y = max(1, bb.height)
        pen = 0.0
        count = 0
        for inst in self.db.instances.values():
            _, cy = inst.bbox.center
            rel_y = (cy - bb.ymin) / float(span_y)  # 0 at bottom (VSS), 1 at top (VDD)
            if self.db.rules.is_pmos(inst.model_name):
                pen += (1.0 - rel_y)
                count += 1
            elif self.db.rules.is_nmos(inst.model_name):
                pen += rel_y
                count += 1
        return pen / max(1, count)

    def evaluate_cost(self) -> float:
        """Composite analog floorplan objective: normalized HPWL + Area + AspectRatio + Well + Rail."""
        bb = self.db.compute_core_bbox()
        hpwl = float(self.compute_hpwl_nm())
        area = float(max(1, bb.area))
        w = max(1.0, float(bb.width))
        h = max(1.0, float(bb.height))
        ratio = max(w / h, h / w)
        aspect_pen = max(0.0, ratio - 1.35) ** 2
        well_viol = float(self.compute_well_violation_nm2()) / max(1.0, self._norm_area * 0.01)
        rail_pen = self.compute_rail_affinity_penalty()

        return (
            0.50 * (hpwl / self._norm_hpwl)
            + 0.30 * (area / self._norm_area)
            + 0.12 * aspect_pen
            + 0.08 * rail_pen
            + 5.0 * well_viol
        )

    # ------------------------------------------------------------------
    # 9 Perturbation Actions (0..8) from native `Paprika::SAPlace`
    # ------------------------------------------------------------------

    def _act_0_swap_external(self) -> bool:
        """Action 0 (`swap_external`): Swap two ungrouped external nodes. Safe no-op if `< 2`."""
        ext_slots = [idx for idx, (kind, _) in enumerate(self.hb_tree.top_nodes) if kind == "external"]
        if len(ext_slots) < 2:
            return False
        a, b = self.rng.sample(ext_slots, 2)
        self.hb_tree.top_nodes[a], self.hb_tree.top_nodes[b] = (
            self.hb_tree.top_nodes[b],
            self.hb_tree.top_nodes[a],
        )
        return True

    def _act_1_move_external(self) -> bool:
        """Action 1 (`move_external`): Delete & reinsert an external B*-Tree node. Safe no-op if empty."""
        ext_slots = [idx for idx, (kind, _) in enumerate(self.hb_tree.top_nodes) if kind == "external"]
        if not ext_slots or len(self.hb_tree.top_nodes) < 2:
            return False
        u = self.rng.choice(ext_slots)
        return self._delete_and_reinsert_top_node(u)

    def _act_2_swap_island(self) -> bool:
        """Action 2 (`swap_island`): Swap two ASF-B*-Tree nodes inside a `SymmetryIsland`."""
        candidates = [isl for isl in self.hb_tree.islands if len(isl.asf_nodes) >= 2]
        if not candidates:
            return False
        isl = self.rng.choice(candidates)
        a, b = self.rng.sample(range(len(isl.asf_nodes)), 2)
        isl.asf_nodes[a], isl.asf_nodes[b] = isl.asf_nodes[b], isl.asf_nodes[a]
        isl.asf_nodes[a].node_id = a
        isl.asf_nodes[b].node_id = b
        return True

    def _act_3_move_island(self) -> bool:
        """Action 3 (`move_island`): Delete and reinsert a node inside an island's `ASF-B*-Tree`."""
        candidates = [isl for isl in self.hb_tree.islands if len(isl.asf_nodes) >= 2]
        if not candidates:
            return False
        isl = self.rng.choice(candidates)
        u = self.rng.randrange(len(isl.asf_nodes))
        return self._delete_and_reinsert_asf_node(isl, u)

    def _act_4_rerote(self) -> bool:
        """Action 4 (`rerote`): Rotate/mirror a device while preserving exact partner symmetry."""
        vertical = self.db.shared_cfg.symisland_is_vertical
        # Prefer upright rotations {0, 180} with occasional {90, 270} exploration
        rot_choices = [0, 180, 90, 270]
        # Collect manipulable units: symmetric pairs, normal nodes, external nodes
        units: List[Tuple[str, Optional[str], bool]] = []
        for isl in self.hb_tree.islands:
            for node in isl.asf_nodes:
                units.append((node.left_inst, None if node.is_self_symmetric else node.right_inst, node.is_self_symmetric))
            for nname in isl.normal_nodes:
                units.append((nname, None, True))
        for ename in self.hb_tree.external_nodes_index_:
            units.append((ename, None, False))

        if not units:
            return False
        left_name, right_name, is_self = self.rng.choice(units)
        li = self.db.instances[left_name]
        if right_name is not None:
            new_rot = self.rng.choice(rot_choices)
            new_mir = self.rng.choice([0, 1])
            if new_rot == li.rotate_time and new_mir == li.mirror_flag:
                new_mir = 1 - new_mir
            li.rotate_time = new_rot
            li.mirror_flag = new_mir
            ri = self.db.instances[right_name]
            r_rot, r_mir = mirror_partner_orientation(new_rot, new_mir, vertical)
            ri.rotate_time = r_rot
            ri.mirror_flag = r_mir
            return True
        if is_self:
            # Spine/normal devices stay upright/flipped (`0` or `180`) for compact axis centering
            new_rot = self.rng.choice([0, 180])
            new_mir = self.rng.choice([0, 1])
            if new_rot == li.rotate_time and new_mir == li.mirror_flag:
                new_rot = 180 - new_rot
            li.rotate_time = new_rot
            li.mirror_flag = new_mir
            return True
        new_rot = self.rng.choice(rot_choices)
        new_mir = self.rng.choice([0, 1])
        li.rotate_time = new_rot
        li.mirror_flag = new_mir
        return True

    def _act_5_resize(self) -> bool:
        """Action 5 (`resize`): Switch PCell aspect-ratio variant (`variant_idx`) if multi-variant."""
        vertical = self.db.shared_cfg.symisland_is_vertical
        multi_units: List[Tuple[str, Optional[str]]] = []
        paired_seen = set()
        for isl in self.hb_tree.islands:
            for node in isl.asf_nodes:
                paired_seen.add(node.left_inst)
                paired_seen.add(node.right_inst)
                li = self.db.instances[node.left_inst]
                if len(li.variants) > 1:
                    multi_units.append((node.left_inst, None if node.is_self_symmetric else node.right_inst))
        for iname, inst in self.db.instances.items():
            if iname not in paired_seen and len(inst.variants) > 1:
                multi_units.append((iname, None))

        if not multi_units:
            return False
        lname, rname = self.rng.choice(multi_units)
        li = self.db.instances[lname]
        other_indices = [k for k in range(len(li.variants)) if k != li.variant_idx]
        if not other_indices:
            return False
        chosen = self.rng.choice(other_indices)
        li.set_variant(chosen, self.db.pins)
        if rname is not None:
            ri = self.db.instances[rname]
            if chosen < len(ri.variants):
                ri.set_variant(chosen, self.db.pins)
            r_rot, r_mir = mirror_partner_orientation(li.rotate_time, li.mirror_flag, vertical)
            ri.rotate_time = r_rot
            ri.mirror_flag = r_mir
        return True

    def _act_6_swap_hierarchy(self) -> bool:
        """Action 6 (`swap_hierarchy`): Swap two hierarchy B*-Tree blocks (or ASF child branches if 1 island)."""
        if len(self.hb_tree.top_nodes) >= 2:
            a, b = self.rng.sample(range(len(self.hb_tree.top_nodes)), 2)
            self.hb_tree.top_nodes[a], self.hb_tree.top_nodes[b] = (
                self.hb_tree.top_nodes[b],
                self.hb_tree.top_nodes[a],
            )
            return True
        # Single-island hierarchy fallback: swap left/right child subtrees of a random ASF node
        candidates = [isl for isl in self.hb_tree.islands if len(isl.asf_nodes) >= 2]
        if not candidates:
            return False
        isl = self.rng.choice(candidates)
        parents_with_children = [
            nid
            for nid in range(len(isl.asf_nodes))
            if isl.left_child.get(nid) is not None or isl.right_child.get(nid) is not None
        ]
        if not parents_with_children:
            return False
        p = self.rng.choice(parents_with_children)
        isl.left_child[p], isl.right_child[p] = isl.right_child.get(p), isl.left_child.get(p)
        return True

    def _act_7_swap_island_normal(self) -> bool:
        """Action 7 (`swap_island_normal`): Swap two `normal` devices across/within contour groups."""
        candidates = [isl for isl in self.hb_tree.islands if len(isl.normal_nodes) >= 2]
        if not candidates:
            return False
        isl = self.rng.choice(candidates)
        locs: List[Tuple[int, int]] = []
        for g in (CONTOUR_TOP, CONTOUR_BOTTOM, CONTOUR_RIGHT, CONTOUR_LEFT):
            for idx in range(len(isl.contour_groups[g])):
                locs.append((g, idx))
        if len(locs) < 2:
            return False
        (g1, i1), (g2, i2) = self.rng.sample(locs, 2)
        v1 = isl.contour_groups[g1][i1]
        v2 = isl.contour_groups[g2][i2]
        isl.contour_groups[g1][i1] = v2
        isl.contour_groups[g2][i2] = v1
        return True

    def _act_8_move_island_normal(self) -> bool:
        """Action 8 (`move_island_normal`): Move a `normal` device to another contour group (`0..3`)."""
        candidates = [isl for isl in self.hb_tree.islands if len(isl.normal_nodes) >= 1]
        if not candidates:
            return False
        isl = self.rng.choice(candidates)
        non_empty_groups = [g for g in (0, 1, 2, 3) if isl.contour_groups[g]]
        if not non_empty_groups:
            return False
        src_g = self.rng.choice(non_empty_groups)
        src_i = self.rng.randrange(len(isl.contour_groups[src_g]))
        nname = isl.contour_groups[src_g].pop(src_i)
        other_groups = [g for g in (0, 1, 2, 3) if g != src_g]
        dst_g = self.rng.choice(other_groups)
        ins_pos = self.rng.randint(0, len(isl.contour_groups[dst_g]))
        isl.contour_groups[dst_g].insert(ins_pos, nname)
        return True

    # ------------------------------------------------------------------
    # B*-Tree Delete & Reinsert Helpers
    # ------------------------------------------------------------------

    def _delete_and_reinsert_asf_node(self, isl: SymmetryIsland, u: int) -> bool:
        if len(isl.asf_nodes) < 2 or isl.root_id is None:
            return False
        # Promote children until `u` is a leaf, then detach `u` and reattach to a random target
        while isl.left_child.get(u) is not None or isl.right_child.get(u) is not None:
            lc = isl.left_child.get(u)
            rc = isl.right_child.get(u)
            child = lc if (lc is not None and (rc is None or self.rng.random() < 0.5)) else rc
            assert child is not None
            self._swap_parent_child_asf(isl, u, child)

        pu = isl.parent.get(u)
        if pu is not None:
            if isl.left_child.get(pu) == u:
                isl.left_child[pu] = None
            elif isl.right_child.get(pu) == u:
                isl.right_child[pu] = None
        isl.parent[u] = None

        others = [nid for nid in range(len(isl.asf_nodes)) if nid != u]
        target = self.rng.choice(others)
        use_left = self.rng.random() < 0.5
        if use_left:
            old_c = isl.left_child.get(target)
            isl.left_child[target] = u
            isl.parent[u] = target
            if old_c is not None:
                isl.left_child[u] = old_c
                isl.parent[old_c] = u
        else:
            old_c = isl.right_child.get(target)
            isl.right_child[target] = u
            isl.parent[u] = target
            if old_c is not None:
                isl.right_child[u] = old_c
                isl.parent[old_c] = u
        return isl.validate_tree()

    @staticmethod
    def _swap_parent_child_asf(isl: SymmetryIsland, p: int, c: int) -> None:
        gp = isl.parent.get(p)
        p_lc = isl.left_child.get(p)
        p_rc = isl.right_child.get(p)
        c_lc = isl.left_child.get(c)
        c_rc = isl.right_child.get(c)

        if gp is None:
            isl.root_id = c
        else:
            if isl.left_child.get(gp) == p:
                isl.left_child[gp] = c
            else:
                isl.right_child[gp] = c
        isl.parent[c] = gp
        isl.parent[p] = c

        if p_lc == c:
            isl.left_child[c] = p
            isl.right_child[c] = p_rc
            if p_rc is not None:
                isl.parent[p_rc] = c
        else:
            isl.right_child[c] = p
            isl.left_child[c] = p_lc
            if p_lc is not None:
                isl.parent[p_lc] = c

        isl.left_child[p] = c_lc
        isl.right_child[p] = c_rc
        if c_lc is not None:
            isl.parent[c_lc] = p
        if c_rc is not None:
            isl.parent[c_rc] = p

    def _delete_and_reinsert_top_node(self, u: int) -> bool:
        if len(self.hb_tree.top_nodes) < 2 or self.hb_tree.top_root is None:
            return False
        # Rebuild top-level permutation cleanly after moving `u`
        order = [idx for idx in range(len(self.hb_tree.top_nodes)) if idx != u]
        ins = self.rng.randint(0, len(order))
        order.insert(ins, u)
        self.hb_tree.top_root = order[0]
        for k, node_idx in enumerate(order):
            self.hb_tree.top_parent[node_idx] = None if k == 0 else order[k - 1]
            self.hb_tree.top_left[node_idx] = (order[k + 1] if (k + 1 < len(order) and k % 2 == 0) else None)
            self.hb_tree.top_right[node_idx] = (order[k + 1] if (k + 1 < len(order) and k % 2 == 1) else None)
        return True

    def apply_action(self, action_id: int) -> bool:
        """Dispatch a single perturbation action `0..8`. Returns `False` on safe no-op."""
        dispatch = {
            0: self._act_0_swap_external,
            1: self._act_1_move_external,
            2: self._act_2_swap_island,
            3: self._act_3_move_island,
            4: self._act_4_rerote,
            5: self._act_5_resize,
            6: self._act_6_swap_hierarchy,
            7: self._act_7_swap_island_normal,
            8: self._act_8_move_island_normal,
        }
        fn = dispatch.get(action_id)
        if fn is None:
            return False
        return fn()

    def run(self) -> SAPlacementReport:
        """Run Simulated Annealing loop using `allconfig.json` cooling schedule."""
        cfg = self.db.shared_cfg
        self.hb_tree.pack()
        init_cost = self.evaluate_cost()
        init_hpwl = self.compute_hpwl_nm()

        cur_cost = init_cost
        best_cost = init_cost
        best_snap = self.hb_tree.snapshot()

        temp = max(1e-6, float(cfg.sa_initial_T))
        min_temp = max(1e-6, float(cfg.sa_min_T))
        # Cooling multiplier: `sa_cooling_rate = 0.3` in PANDA corresponds to `T *= (1 - 0.3) = 0.7`
        cool_rate = float(cfg.sa_cooling_rate)
        decay = (1.0 - cool_rate) if 0.0 < cool_rate <= 0.5 else min(0.95, max(0.5, cool_rate))
        n_units = max(4, len(self.db.instances))
        moves_per_t = max(4, int(cfg.sa_moves_per_T_factor) * n_units)

        temp_steps = 0
        total_moves = 0
        accepted_moves = 0
        noop_moves = 0
        attempts = {ACTION_NAMES[a]: 0 for a in self.actions}
        accepts = {ACTION_NAMES[a]: 0 for a in self.actions}

        while temp >= min_temp and temp_steps < 200:
            temp_steps += 1
            for _ in range(moves_per_t):
                act = self.rng.choice(self.actions)
                aname = ACTION_NAMES[act]
                attempts[aname] = attempts.get(aname, 0) + 1
                prev_snap = self.hb_tree.snapshot()
                changed = self.apply_action(act)
                if not changed:
                    noop_moves += 1
                    continue
                total_moves += 1
                self.hb_tree.pack()
                new_cost = self.evaluate_cost()
                delta = new_cost - cur_cost
                # Scale temperature relative to normalized cost (~O(1))
                eff_temp = max(1e-6, temp * 0.01)
                accept = (delta <= 0.0) or (self.rng.random() < math.exp(-delta / eff_temp))
                if accept:
                    cur_cost = new_cost
                    accepted_moves += 1
                    accepts[aname] = accepts.get(aname, 0) + 1
                    if new_cost < best_cost:
                        best_cost = new_cost
                        best_snap = self.hb_tree.snapshot()
                else:
                    self.hb_tree.restore(prev_snap)
            temp *= decay

        # Restore global best topological floorplan
        self.hb_tree.restore(best_snap)
        best_bb = self.hb_tree.pack()
        best_hpwl = self.compute_hpwl_nm()
        return SAPlacementReport(
            initial_cost=round(init_cost, 6),
            best_cost=round(best_cost, 6),
            initial_hpwl_nm=init_hpwl,
            best_hpwl_nm=best_hpwl,
            best_area_um2=round(best_bb.area / 1e6, 4),
            temperature_steps=temp_steps,
            total_moves=total_moves,
            accepted_moves=accepted_moves,
            noop_moves=noop_moves,
            action_attempts=attempts,
            action_accepts=accepts,
        )
