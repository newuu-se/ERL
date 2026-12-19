#!/usr/bin/env bash
# Packs two training runs into erl-policies.tar.gz, the asset of a policy release
# (layout and loading contract: README, "Published policies").
# Usage: scripts/package_policies.sh <forward_run_dir> <return_run_dir>
#   e.g. scripts/package_policies.sh checkpoints checkpoints/return
# Writes erl-policies.tar.gz to the current directory and prints its sha256.
set -euo pipefail

if [[ $# -ne 2 ]]; then
  echo "usage: $0 <forward_run_dir> <return_run_dir>" >&2
  exit 2
fi

stage=$(mktemp -d)
trap 'rm -rf "$stage"' EXIT

for pair in "forward:$1" "return:$2"; do
  trip=${pair%%:*}
  dir=${pair#*:}
  for f in policy_best.pth run_config.json; do
    if [[ ! -f "$dir/$f" ]]; then
      echo "error: $dir/$f not found (the $trip run folder)" >&2
      exit 1
    fi
  done
  # Catches swapped arguments: rl/train.py records the trip in run_config.json.
  if ! grep -Eq "\"trip\": *\"$trip\"" "$dir/run_config.json"; then
    echo "error: $dir/run_config.json is not a $trip run" >&2
    exit 1
  fi
  # The release ships the best checkpoint under a trip-neutral name.
  mkdir -p "$stage/policies/$trip"
  cp "$dir/policy_best.pth" "$stage/policies/$trip/policy.pth"
  cp "$dir/run_config.json" "$stage/policies/$trip/run_config.json"
done

# macOS tar would otherwise add ._* files and extended attributes, which GNU tar
# in the server's Docker build warns about; --numeric-owner keeps the local user name out.
COPYFILE_DISABLE=1 tar -czf erl-policies.tar.gz --no-xattrs --numeric-owner \
  -C "$stage" policies

# This hash goes into policies/manifest.json; the inference server pins it too.
if command -v sha256sum >/dev/null; then
  sha256sum erl-policies.tar.gz
else
  shasum -a 256 erl-policies.tar.gz
fi
