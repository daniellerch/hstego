#!/bin/bash
set -euo pipefail

# Install and test the snap built by prepare.sh. Run from the repository root:
#   ./hstego-snap/test-snap.sh
#
# Requirements:
#   ./hstego-snap/prepare.sh
#
# To upload it to the Snap Store: ./hstego-snap/upload-snap.sh

VERSION=$(sed -n "s/^version: *'\(.*\)'.*/\1/p" hstego-snap/snap/snapcraft.yaml)
SNAP_FILE="hstego-snap/hstego_${VERSION}_amd64.snap"

if [[ ! -f "$SNAP_FILE" ]]; then
    echo "ERROR: $SNAP_FILE not found. Run ./hstego-snap/prepare.sh first." >&2
    exit 1
fi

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

echo "Opening the graphical interface: test it and close it to finish."
hstego

echo "To upload the snap to the store:"
echo "  ./hstego-snap/upload-snap.sh"
echo "To go back to the version in the store:"
echo "  sudo snap refresh hstego --amend"
