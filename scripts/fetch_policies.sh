#!/usr/bin/env bash
# Downloads the policy asset that policies/manifest.json names to ./erl-policies.tar.gz:
# the release policy-v<version> once it exists, its release candidate before that.
# Usage: scripts/fetch_policies.sh   (needs gh, logged in or with GH_TOKEN set, and jq)
set -euo pipefail

manifest="$(dirname "$0")/../policies/manifest.json"
if [[ ! -f "$manifest" ]]; then
  echo "error: $manifest not found" >&2
  exit 1
fi
version=$(jq -er .version "$manifest")
candidate=$(jq -er .candidate "$manifest")

# After a release the manifest must still describe the released bytes, so they are
# what gets checked; a changed manifest with an old version then fails its sha256 check.
if gh release view "policy-v$version" >/dev/null 2>&1; then
  tag="policy-v$version"
else
  tag="$candidate"
fi
echo "downloading erl-policies.tar.gz from $tag"
gh release download "$tag" --pattern erl-policies.tar.gz --clobber
