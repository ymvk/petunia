#!/usr/bin/env python3
"""Check an installed petunia wheel: its version, its type stub, a write and read back, and its remote reads.

    python check_wheel.py VERSION [FEATURES]

FEATURES is the comma-separated list the wheel was built with, as the wheels workflow names it.
With `remote` among them, a URL must be opened rather than refused: the image is read again
through a file:// URL, and an http URL with nothing behind it must fail to connect. Without
`remote`, a URL must be refused. Nothing here reaches the network.
"""

import os
import pathlib
import sys
import tempfile

import numpy as np
import petunia


def main():
    version = sys.argv[1]
    features = {f.strip() for f in (sys.argv[2] if len(sys.argv) > 2 else "").split(",") if f.strip()}
    assert petunia.__version__ == version, f"petunia {petunia.__version__}, not {version}"
    # A type checker reads the stub, and only where the marker says the package is typed.
    package = pathlib.Path(petunia.__file__).parent
    for name in ("__init__.pyi", "py.typed"):
        assert (package / name).is_file(), f"the wheel lacks petunia/{name}"

    pixels = (np.arange(48 * 64 * 3) % 251).astype(np.uint8).reshape(48, 64, 3)
    with tempfile.TemporaryDirectory() as tmp:
        path = os.path.join(tmp, "check.png")
        petunia.write(pixels, path)
        read = petunia.Scan(path).level(0)[0:48, 0:64]
        assert read.shape == pixels.shape and (read == pixels).all(), "a PNG did not read back as written"

        # Nothing listens on the discard port, so a remote build fails to connect.
        url = "http://127.0.0.1:9/check.png"
        try:
            petunia.Scan.open_remote(url, resilient=False)
            raise AssertionError(f"{url} opened")
        except petunia.PetuniaError as e:
            # A remote build tries the URL and fails however the platform reports it.
            refused = "no remote support" in str(e)
        if "remote" in features:
            assert not refused, "the wheel was to be built with remote, but refuses URLs"
            # as_uri() gives file:///C:/... on Windows, where "file://" + path is no URL.
            read = petunia.Scan(pathlib.Path(path).as_uri()).level(0)[0:48, 0:64]
            assert (read == pixels).all(), "the PNG read through a file:// URL differs"
        else:
            assert refused, "the wheel was built without remote, but opens URLs"

    print(f"petunia {version} works" + (" and reads URLs" if "remote" in features else ""))


if __name__ == "__main__":
    main()
