"""Load complete UrbanVerse USD worlds and audit their Isaac Sim composition."""

import argparse
import json
from math import isclose
import os
from pathlib import Path
from sysconfig import get_path
import warnings


WORLD_FILES = ("World0.usd", "Collected_export_version/export_version.usd", "export_version.usd")
SOURCE_ROBOT_PATH = "/World/envs/env_0/Robot"
ROOT_METADATA = (
    "defaultPrim", "upAxis", "metersPerUnit", "timeCodesPerSecond", "framesPerSecond",
    "startTimeCode", "endTimeCode", "customLayerData",
)


def prepare_glb_payload_support():
    """Advertise the bundled GLB format before OpenUSD initializes its format registry."""
    site_packages = Path(get_path("purelib"))
    manifests = tuple(site_packages.glob(
        "isaacsim/extscache/omni.kit.asset_converter-*/asset_converter_native_bindings/libs/resources/plugInfo.json"
    ))
    if len(manifests) != 1:
        return
    resources = str(manifests[0].parent)
    configured = os.environ.get("PXR_PLUGINPATH_NAME", "")
    if resources not in configured.split(os.pathsep):
        os.environ["PXR_PLUGINPATH_NAME"] = os.pathsep.join(filter(None, [resources, configured]))


def resolve_world(path):
    """Resolve either a collected scene directory or its original root USD."""
    path = Path(path).expanduser().resolve()
    if path.is_dir():
        roots = [path / name for name in WORLD_FILES if (path / name).is_file()]
        if len(roots) != 1:
            raise ValueError(f"Expected exactly one UrbanVerse world in {path}, found {len(roots)}.")
        return roots[0]
    if path.is_file() and path.suffix.lower() in {".usd", ".usda", ".usdc"}:
        return path
    raise FileNotFoundError(f"UrbanVerse world USD was not found at {path}.")


def physics_scene_paths(stage):
    """Return the existing PhysX scene paths for the Isaac Lab simulation config."""
    from pxr import UsdPhysics

    return [str(prim.GetPath()) for prim in stage.Traverse() if prim.IsA(UsdPhysics.Scene)]


def _require_z_up_metres(stage):
    from pxr import UsdGeom

    axis = UsdGeom.GetStageUpAxis(stage)
    metres = UsdGeom.GetStageMetersPerUnit(stage)
    if axis != UsdGeom.Tokens.z or not isclose(metres, 1.0):
        raise ValueError(f"Expected a metre-scale Z-up UrbanVerse scene, got {metres} m/unit, {axis}-up.")


def _ensure_glb_payload_support():
    """Register Kit's asset-reader plugin when a minimal experience omitted it."""
    import omni.kit.app
    from pxr import Sdf

    if Sdf.FileFormat.FindByExtension("glb", "usd") is not None:
        return
    try:
        manager = omni.kit.app.get_app().get_extension_manager()
        manager.set_extension_enabled_immediate("omni.kit.asset_converter", True)
    except RuntimeError as exc:
        warnings.warn(f"Could not enable Kit's GLB payload reader: {exc}", RuntimeWarning, stacklevel=2)
    else:
        if Sdf.FileFormat.FindByExtension("glb", "usd") is None:
            warnings.warn("Kit did not register a GLB payload reader.", RuntimeWarning, stacklevel=2)


def open_world(path, *, deactivate_source_robot=True):
    """Open all root prims in running Kit, retaining relative assets and original layers."""
    import omni.usd

    source = resolve_world(path)
    _ensure_glb_payload_support()
    context = omni.usd.get_context()
    if not context.open_stage(str(source)):
        raise RuntimeError(f"Isaac Sim could not open {source}.")
    stage = context.get_stage()
    _require_z_up_metres(stage)
    stage.SetEditTarget(stage.GetSessionLayer())
    if deactivate_source_robot:
        source_robot = stage.GetPrimAtPath(SOURCE_ROBOT_PATH)
        if source_robot and source_robot.IsActive():
            source_robot.SetActive(False)
    return stage


def create_overlay(path, destination):
    """Create a relocatable editable layer over the original scene package."""
    from pxr import Sdf

    source = resolve_world(path)
    destination = Path(destination).expanduser().resolve()
    if destination.suffix != ".usda":
        raise ValueError(f"Expected a .usda overlay path, got {destination}.")
    source_layer = Sdf.Layer.FindOrOpen(str(source))
    if not source_layer:
        raise ValueError(f"Could not parse source layer {source}.")

    relative_source = Path(os.path.relpath(source, destination.parent)).as_posix()
    if not relative_source.startswith("."):
        relative_source = f"./{relative_source}"
    if destination.exists():
        existing = Sdf.Layer.FindOrOpen(str(destination))
        if not existing or existing.subLayerPaths != [relative_source]:
            raise FileExistsError(f"An unrelated overlay already exists at {destination}.")
        return destination

    destination.parent.mkdir(parents=True, exist_ok=True)
    target = Sdf.Layer.CreateNew(str(destination))
    target.subLayerPaths = [relative_source]
    for name in ROOT_METADATA:
        if source_layer.pseudoRoot.HasInfo(name):
            target.pseudoRoot.SetInfo(name, source_layer.pseudoRoot.GetInfo(name))
    if source_layer.GetPrimAtPath(SOURCE_ROBOT_PATH):
        Sdf.CreatePrimInLayer(target, SOURCE_ROBOT_PATH).active = False
    if not target.Save():
        raise RuntimeError(f"Could not write {destination}.")
    return destination
