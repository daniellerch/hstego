#!/bin/bash
set -euo pipefail

# Upload the snap built by prepare.sh to the Snap Store (stable channel).
# Run from the repository root:
#   ./hstego-snap/upload-snap.sh
#
# Requirements:
#   ./hstego-snap/prepare.sh
#   ./hstego-snap/test-snap.sh
#   snapcraft login

VERSION=$(sed -n "s/^version: *'\(.*\)'.*/\1/p" hstego-snap/snap/snapcraft.yaml)
SNAP_FILE="hstego-snap/hstego_${VERSION}_amd64.snap"

if [[ ! -f "$SNAP_FILE" ]]; then
    echo "ERROR: $SNAP_FILE not found. Run ./hstego-snap/prepare.sh first." >&2
    exit 1
fi

snapcraft upload --release=stable "$SNAP_FILE"
snapcraft status hstego

echo "To replace the local installation with the version in the store:"
echo "  sudo snap refresh hstego --amend"
