"""`py_paprika`: Standalone Python reproduction of PANDA's `Paprika` analog placement backend."""

from .analytical_placer import AnalyticalPlacementReport, AnalyticalPlacer
from .cli import main, run_placement_pipeline
from .db import (
    Box,
    PCellTemplate,
    PlaceHierDB,
    PlaceInstance,
    PlaceNet,
    PlacePRConfig,
    PlacePin,
    PlacementRules,
    SharedConfig,
    SymmetryGroupSpec,
    mirror_partner_orientation,
    transform_box_panda,
    transform_point_panda,
    transform_polygon_panda,
)
from .gds_io import GdsCell, GdsLibrary, GdsPolygon, GdsText, audit_gds_file, read_gds, write_gds
from .hb_tree import ASFNode, HBStarTree, SymmetryIsland
from .parsers import build_place_hierdb, validate_placement_pr
from .post_place import PostPlaceSummary, run_post_placement, synthesize_nwells
from .sa_placer import ACTION_NAMES, SAPlacementReport, SAPlacer
from .verifier import PlacementVerificationReport, verify_placement_gds

__version__ = "0.1.0"

__all__ = [
    "ACTION_NAMES",
    "ASFNode",
    "AnalyticalPlacementReport",
    "AnalyticalPlacer",
    "Box",
    "GdsCell",
    "GdsLibrary",
    "GdsPolygon",
    "GdsText",
    "HBStarTree",
    "PCellTemplate",
    "PlaceHierDB",
    "PlaceInstance",
    "PlaceNet",
    "PlacePRConfig",
    "PlacePin",
    "PlacementRules",
    "PlacementVerificationReport",
    "PostPlaceSummary",
    "SAPlacementReport",
    "SAPlacer",
    "SharedConfig",
    "SymmetryGroupSpec",
    "SymmetryIsland",
    "__version__",
    "audit_gds_file",
    "build_place_hierdb",
    "main",
    "mirror_partner_orientation",
    "read_gds",
    "run_placement_pipeline",
    "run_post_placement",
    "synthesize_nwells",
    "transform_box_panda",
    "transform_point_panda",
    "transform_polygon_panda",
    "validate_placement_pr",
    "verify_placement_gds",
    "write_gds",
]

