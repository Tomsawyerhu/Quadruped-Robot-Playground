"""Install and verify the QuadrupedCodeBench dataset, USD task layers, custom prop assets, and Unitree Go2 assets."""
from __future__ import annotations

import argparse
from hashlib import sha256
import json
import os
from pathlib import Path, PurePosixPath
import re
import shutil
import subprocess
import tarfile
from tempfile import TemporaryDirectory

DATA = Path(__file__).resolve().parent / "data"


def read(path: Path):
    return json.loads(path.read_bytes())


def require(ok: bool, reason: str) -> None:
    if not ok:
        raise ValueError(reason)


def digest(path: Path) -> str:
    h = sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(8 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def hashes(path: Path) -> dict[str, str]:
    result = {}
    for line in path.read_text(encoding="utf8").splitlines():
        if not line.strip():
            continue
        checksum, name = line.split("  ", 1)
        require(
            not Path(name).is_absolute()
            and ".." not in Path(name).parts
            and name not in result
            and re.fullmatch(r"[a-f0-9]{64}", checksum) is not None,
            f"Bad manifest entry {name}",
        )
        result[name] = checksum
    return result


def verify(path: Path, checksum: str, size: int | None = None) -> None:
    require(
        path.is_file() and (size is None or path.stat().st_size == size) and digest(path) == checksum,
        f"Missing or changed file: {path}",
    )


def _expected_task_ids() -> set[str]:
    ids = {
        f"{family}-{i:02d}"
        for family in ("Path", "Order", "Search", "QA")
        for i in range(1, 25)
    }
    ids.update(f"Inspection-{i:02d}" for i in range(1, 13))
    return ids


def _scene_number_for_task(task_id: str) -> str:
    _, num_str = task_id.split("-", 1)
    idx = int(num_str)
    scene_idx = ((idx - 1) % 12) + 1
    return f"{scene_idx:02d}"


def check_package():
    files = hashes(DATA / "package.sha256")
    for name, checksum in files.items():
        verify(DATA / name, checksum)
    catalog = read(DATA / "task-specs.json")
    world = read(DATA / "craftbench-manifest.json")
    stages = hashes(DATA / "stages.sha256")
    expected_ids = _expected_task_ids()
    require(
        len(catalog["tasks"]) == 108 and expected_ids == {t["id"] for t in catalog["tasks"]},
        "Task index mismatch (expected 108 canonical tasks)",
    )
    require(len(world["scenes"]) == len(stages) == 12, "World index mismatch")
    links = {}
    for scene in world["scenes"]:
        n = scene["number"]
        item = f'scenes/{scene["id"]}/{world["stage"]}'
        require(
            item in stages
            and re.fullmatch(r"scene_\d\d_[a-z0-9_]+", scene["id"]) is not None
            and scene["archive_path"] == scene["id"] + "/Collected_export_version.tar",
            "Unexpected scene layout",
        )
        links[n] = item
    active_usda = set()
    for task in catalog["tasks"]:
        name = task["scene_file"]
        require(
            files[name] == task["evidence"]["scene_sha256"]
            and task["acceptance"]["qualified"]
            and task["acceptance"]["family"] == task["task"]
            and task["seed"] == 42,
            task["id"],
        )
        chain = set()
        cur = name
        while cur in files:
            require(cur.endswith(".usda") and cur not in chain, f"Layer cycle: {cur}")
            chain.add(cur)
            f = DATA / cur
            txt = f.read_text(encoding="utf8")
            sub_m = re.search(r"subLayers\s*=\s*\[\s*@([^@]+)@\s*\]", txt)
            require(sub_m is not None, f"Expected one subLayers entry in {cur}")
            sublayer = (f.parent / sub_m.group(1)).resolve().relative_to(DATA).as_posix()
            for ref in re.findall(r"@([^@]+)@", txt):
                resolved = (f.parent / ref).resolve().relative_to(DATA).as_posix()
                require(
                    resolved in files or resolved in stages,
                    f"Missing referenced USD/asset {resolved} in {cur}",
                )
            cur = sublayer
        scene_num = _scene_number_for_task(task["id"])
        require(cur == links[scene_num], f"Wrong scene for {task['id']}: {cur} != {links[scene_num]}")
        active_usda.update(chain)
    require(
        active_usda == {f for f in files if f.endswith(".usda")},
        "Unreferenced or absent USD layer",
    )
    return world, stages, files


def fetch_hf(repo, revision, name, parent):
    from huggingface_hub import hf_hub_download

    return Path(
        hf_hub_download(
            repo_id=repo,
            repo_type="dataset",
            revision=revision,
            filename=name,
            local_dir=parent,
        )
    )


def install_file(dst: Path, checksum: str, size: int, args, writer) -> None:
    if args.verify_only or dst.exists() or dst.is_symlink():
        verify(dst, checksum, size)
        return
    dst.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=dst.parent) as tmp:
        candidate = writer(Path(tmp))
        verify(candidate, checksum, size)
        candidate.rename(dst)


def unpack(archive: Path, target: Path) -> None:
    with tarfile.open(archive, mode="r:") as src:
        members = src.getmembers()
        for member in members:
            parts = PurePosixPath(member.name)
            require(
                not parts.is_absolute()
                and ".." not in parts.parts
                and (member.isfile() or member.isdir()),
                f"Unexpected entry in archive: {member.name}",
            )
        src.extractall(path=target, members=members)


def install_scene(root: Path, manifest: dict, item: dict, stages: dict, args) -> None:
    name = item["id"]
    dst = root / "scenes" / name
    entry = manifest["stage"]
    checksum = stages[f"scenes/{name}/{entry}"]
    expected = dict(
        dataset_scene=name,
        repo=manifest["repo"],
        revision=manifest["revision"],
        license=manifest["license"],
        stage=entry,
        archive_bytes=item["archive_bytes"],
        archive_sha256=item["archive_sha256"],
    )
    if not args.verify_only and not dst.exists():
        archive = root / "downloads" / item["archive_path"]
        if not archive.is_file():
            require(not args.offline, f"Archive required offline: {archive}")
            archive = fetch_hf(manifest["repo"], manifest["revision"], item["archive_path"], root / "downloads")
        verify(archive, item["archive_sha256"], item["archive_bytes"])
        dst.parent.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(dir=dst.parent) as tmp:
            work = Path(tmp) / "payload"
            work.mkdir()
            unpack(archive, work)
            verify(work / entry, checksum)
            (work / "urbanverse-source.json").write_text(json.dumps(expected, indent=2) + "\n", encoding="utf8")
            work.rename(dst)
    verify(dst / entry, checksum)
    marker = read(dst / "urbanverse-source.json")
    if "archive_bytes" not in marker:
        archive = root / "downloads" / item["archive_path"]
        verify(archive, item["archive_sha256"], item["archive_bytes"])
        marker["archive_bytes"] = archive.stat().st_size
    require(all(marker.get(k) == v for k, v in expected.items()), f"Wrong source: {name}")


def install_unitree(root: Path, args) -> None:
    robot = read(DATA / "unitree-source.json")
    policy = read(DATA / "source-provenance.json")
    for rec in robot["assets"]:
        name = rec["path"]
        require(name.startswith("Go2/usd/") and ".." not in Path(name).parts, "Unexpected robot path")

        def get(tmp, asset_name=name):
            require(not args.offline, f"Missing robot asset: {asset_name}")
            return fetch_hf(robot["repository"], robot["revision"], asset_name, tmp)

        install_file(root / robot["revision"] / name, rec["sha256"], rec["size"], args, get)
    for name, rec in policy["files"].items():
        require(
            rec["source"]
            == f'https://raw.githubusercontent.com/unitreerobotics/unitree_rl_lab/{policy["commit"]}/deploy/robots/go2/config/policy/velocity/v0/{name}'
            and not Path(name).is_absolute()
            and ".." not in Path(name).parts,
            "Unexpected policy source",
        )

        def download(tmp, asset_name=name, asset_rec=rec):
            require(not args.offline, f"Missing policy asset: {asset_name}")
            out = tmp / "asset"
            subprocess.run(
                [
                    "curl",
                    "--proto",
                    "=https",
                    "--fail",
                    "--silent",
                    "--show-error",
                    "--location",
                    "--retry",
                    "3",
                    "--connect-timeout",
                    "30",
                    "-o",
                    str(out),
                    asset_rec["source"],
                ],
                check=True,
            )
            return out

        install_file(root / ("policy-" + policy["commit"][:7]) / name, rec["sha256"], rec["size_bytes"], args, download)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=os.environ.get("GO2_ROOT"))
    parser.add_argument(
        "--scene",
        type=int,
        choices=range(1, 13),
        action="append",
        help="Scene number (1..12), repeatable. Default: all twelve.",
    )
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--check-package", action="store_true", help="Only check bundled layers and 108-task metadata")
    mode.add_argument("--verify-only", action="store_true", help="Check an installed tree without writes or downloads")
    mode.add_argument("--offline", action="store_true", help="Install from existing archives and Unitree assets")
    args = parser.parse_args()
    manifest, stages, files = check_package()
    n_task_layers = sum(1 for f in files if f.startswith("tasks/") and f.endswith(".usda"))
    n_world_layers = sum(1 for f in files if f.startswith("worlds/") and f.endswith(".usda"))
    print(f"Package OK: 108 tasks, {n_task_layers} task layers, {n_world_layers} world layers.", flush=True)
    if args.check_package:
        return
    if not args.root:
        parser.error("Pass --root or set GO2_ROOT to the parent directory of craftbench/")
    root = args.root.expanduser().resolve() / "craftbench"
    install_unitree(root / "unitree-official", args)
    for item in manifest["scenes"]:
        n = item["number"]
        if args.scene and int(n) not in args.scene:
            continue
        install_scene(root, manifest, item, stages, args)
        for name, checksum in files.items():
            if name.startswith((f"tasks/scene_{n}_", f"tasks/native_extended_{n}_", f"worlds/scene_{n}_")):
                src = DATA / name
                install_file(
                    root / name,
                    checksum,
                    src.stat().st_size,
                    args,
                    lambda tmp, s=src: Path(shutil.copyfile(s, tmp / "asset")),
                )
        print(f"OK {n}  {item['id']}", flush=True)
    # Install shared custom prop assets referenced across scenes.
    for name, checksum in files.items():
        if name.startswith("tasks/native_extended_assets/"):
            src = DATA / name
            install_file(
                root / name,
                checksum,
                src.stat().st_size,
                args,
                lambda tmp, s=src: Path(shutil.copyfile(s, tmp / "asset")),
            )
    print(f"Verified {root}")


if __name__ == "__main__":
    main()
