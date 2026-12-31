#!/usr/bin/env python3
"""Compatibility vectors shared by desktop HStego and the Pyodide runtime."""

import random
import struct
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import hstegolib


PASSWORD = "vector-password"
SEED = 66375066344264897145840997065870866546478779059598254101004940832739266138599
HEADER_KEY = "4207c94ded3eb7c86ca8e33cb7576ec5b2f9e55aa559d9305b2d9da5dd540e7a"
HEADER = "000102030405060708090a0b0c0d0e0fe3ea10cc4f4d99a9664cdcc138f4ee06a3a06a9f8a054187"
PACKED = "48433100000000000000005c78daf3082e494dcf57284b4d2ec92f522848acccc94f4c61f8ef410d61007ab62419"


def main():
    assert hstegolib.derive_password_seed(PASSWORD) == SEED
    key = hstegolib.derive_header_key(PASSWORD)
    assert key.hex() == HEADER_KEY

    nonce = bytes(range(16))
    plaintext = struct.pack("!4sI", hstegolib.HEADER_MAGIC, 123456)
    cipher = hstegolib.AES.new(key, hstegolib.AES.MODE_EAX, nonce=nonce)
    ciphertext, tag = cipher.encrypt_and_digest(plaintext)
    assert (nonce + tag + ciphertext).hex() == HEADER

    data = b"HStego vector payload\x00\xff" * 4
    packed = hstegolib.Cipher(PASSWORD).pack_plaintext(data)
    assert packed.hex() == PACKED
    assert hstegolib.encrypted_payload_size(data) == 94

    values = list(range(20))
    random.seed(SEED)
    random.shuffle(values)
    assert values == [14, 7, 16, 19, 4, 9, 0, 10, 18, 11, 8, 12, 1, 6, 15, 5, 17, 3, 2, 13]
    assert hstegolib.split_lengths_by_capacity(97, [10, 20, 30, 40]) == [10, 19, 29, 39]


if __name__ == "__main__":
    main()
