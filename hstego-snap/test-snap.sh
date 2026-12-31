#!/bin/bash
set -euo pipefail

# Test the snap built by prepare.sh and, after confirmation, upload it to the
# Snap Store (stable channel). Run from the repository root:
#   ./hstego-snap/test-snap.sh
#
# Requirements:
#   ./hstego-snap/prepare.sh
#   snapcraft login   (only to upload)

VERSION=$(sed -n "s/^version: *'\(.*\)'.*/\1/p" hstego-snap/snap/snapcraft.yaml)
SNAP_FILE="hstego-snap/hstego_${VERSION}_amd64.snap"

if [[ ! -f "$SNAP_FILE" ]]; then
    echo "ERROR: $SNAP_FILE not found. Run ./hstego-snap/prepare.sh first." >&2
    exit 1
fi

confirm() {
    local answer
    read -r -p "$1 [y/N] " answer
    [[ "$answer" == [yY] ]]
}

echo "Installing $SNAP_FILE"
sudo snap install "$SNAP_FILE" --dangerous

# The snap can only read non-hidden files in the home directory.
TEST_DIR=$(mktemp -d "$HOME/hstego-test.XXXXXX")
trap 'rm -rf "$TEST_DIR"' EXIT
MESSAGE="$TEST_DIR/message.txt"
cp testing/input-secret-small.txt "$MESSAGE"

for cover in cover.png cover_color.png cover.jpg cover_color.jpg; do
    echo -n "$cover: "
    cp "testing/$cover" "$TEST_DIR/"
    stego="$TEST_DIR/stego-$cover"
    output="$TEST_DIR/$cover.out"
    log="$TEST_DIR/log.txt"
    if ! { hstego embed "$MESSAGE" "$TEST_DIR/$cover" "$stego" p4ssw0rd &&
           hstego extract "$stego" "$output" p4ssw0rd; } > "$log" 2>&1 ||
       ! cmp -s "$MESSAGE" "$output"; then
        echo "FAILED"
        cat "$log" >&2
        exit 1
    fi
    echo "OK"
done

echo "Opening the graphical interface: test it and close it to continue."
hstego
if ! confirm "Does the graphical interface work?"; then
    echo "Not uploaded."
    exit 1
fi

if ! confirm "Upload $SNAP_FILE to the Snap Store, stable channel?"; then
    echo "Not uploaded. To go back to the version in the store:"
    echo "  sudo snap refresh hstego --amend"
    exit 0
fi

snapcraft upload --release=stable "$SNAP_FILE"
snapcraft status hstego

# Replace the local installation with the one from the store.
sudo snap refresh hstego --amend
