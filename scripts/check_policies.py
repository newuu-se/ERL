"""Checks a policy release asset against policies/manifest.json and the loading
contract in README.md ("Published policies"). CI runs it on every pull request and
before each release; locally, after scripts/fetch_policies.sh or package_policies.sh:

    python scripts/check_policies.py erl-policies.tar.gz

Needs torch and tianshou (requirements.txt). Stops at the first failure.
"""

import hashlib
import io
import json
import re
import sys
import tarfile
from pathlib import Path

import torch
from tianshou.utils.net.common import Net
from tianshou.utils.net.continuous import ContinuousActorProbabilistic

MANIFEST = Path(__file__).resolve().parent.parent / "policies" / "manifest.json"
TRIPS = ("forward", "return")
FILES = {f"policies/{t}/{n}" for t in TRIPS for n in ("policy.pth", "run_config.json")}
DIRS = {"policies"} | {f"policies/{t}" for t in TRIPS}
# rl/train.py saves the whole algorithm ("policy.actor."); a bare policy saves "actor.".
ACTOR_PREFIXES = ("policy.actor.", "actor.")


def fail(message: str) -> None:
    sys.exit(f"error: {message}")


def check_manifest(manifest: dict) -> None:
    version = manifest.get("version", "")
    if not re.fullmatch(r"\d+\.\d+\.\d+", version):
        fail(f"manifest version {version!r} is not X.Y.Z")
    # The candidate must be a pre-release of this version, so an old candidate's
    # bytes can never be published under a new version number.
    if not re.fullmatch(rf"policy-v{re.escape(version)}-rc\.\d+", manifest.get("candidate", "")):
        fail(f"manifest candidate must be policy-v{version}-rc.N")
    for key in ("sha256", "title", "notes"):
        if not manifest.get(key):
            fail(f"manifest has no {key}")


def read_members(asset: Path) -> dict[str, bytes]:
    """The asset's files, read in memory (nothing is extracted to disk)."""
    files = {}
    with tarfile.open(asset, "r:gz") as tar:
        for member in tar.getmembers():
            name = member.name.rstrip("/")
            if member.isdir() and name in DIRS:
                continue
            if not member.isfile() or name not in FILES:
                fail(f"unexpected entry in the asset: {member.name}")
            files[name] = tar.extractfile(member).read()
    if missing := FILES - files.keys():
        fail(f"missing from the asset: {', '.join(sorted(missing))}")
    return files


def check_run_config(trip: str, raw: bytes) -> None:
    config = json.loads(raw)
    # Catches forward and return swapped inside the archive.
    if config.get("trip") != trip:
        fail(f"policies/{trip}/run_config.json is a {config.get('trip')!r} run")
    if config.get("target_semantics") != "floor":
        fail(f"policies/{trip} was trained under {config.get('target_semantics')!r}, not 'floor'")
    # The inference server reads the deadline from here.
    if not isinstance(config.get("deadline_s"), (int, float)) or config["deadline_s"] <= 0:
        fail(f"policies/{trip}/run_config.json has no positive deadline_s")


def check_policy(trip: str, raw: bytes) -> None:
    state = torch.load(io.BytesIO(raw), map_location="cpu", weights_only=True)
    for prefix in ACTOR_PREFIXES:
        actor_state = {k[len(prefix):]: v for k, v in state.items() if k.startswith(prefix)}
        if actor_state:
            break
    else:
        fail(f"policies/{trip}/policy.pth has no keys starting with {ACTOR_PREFIXES}")
    # Built exactly as the README's contract says, as the server does; strict
    # loading fails on any missing or extra weight, sigma_param included.
    actor = ContinuousActorProbabilistic(
        preprocess_net=Net(state_shape=(19,), hidden_sizes=[256, 128, 64]),
        action_shape=(1,),
        unbounded=True,
    )
    actor.load_state_dict(actor_state, strict=True)
    with torch.no_grad():
        (mean, _sigma), _ = actor(torch.zeros(1, 19))
    if mean.shape != (1, 1) or not torch.isfinite(mean).all():
        fail(f"policies/{trip}/policy.pth gives no finite action for a zero observation")


def main() -> None:
    if len(sys.argv) != 2:
        sys.exit("usage: python scripts/check_policies.py <erl-policies.tar.gz>")
    asset = Path(sys.argv[1])
    if not asset.is_file():
        fail(f"{asset} not found")
    manifest = json.loads(MANIFEST.read_text())
    check_manifest(manifest)

    digest = hashlib.sha256(asset.read_bytes()).hexdigest()
    if digest != manifest["sha256"]:
        # Once policy-v<version> exists, scripts/fetch_policies.sh fetches the released
        # asset, so a mismatch also means new policies need a new version.
        fail(
            f"{asset} has sha256 {digest}, the manifest says {manifest['sha256']} "
            "(new policies need a new version and candidate)"
        )

    files = read_members(asset)
    for trip in TRIPS:
        check_run_config(trip, files[f"policies/{trip}/run_config.json"])
        check_policy(trip, files[f"policies/{trip}/policy.pth"])
    print(f"ok: {asset} matches the manifest (v{manifest['version']}) and the contract")


if __name__ == "__main__":
    main()
