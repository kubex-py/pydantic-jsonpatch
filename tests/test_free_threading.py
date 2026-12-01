from __future__ import annotations

import json
import os
import subprocess
import sys
import sysconfig
from concurrent.futures import ThreadPoolExecutor

import pytest

from pydantic_jsonpatcher import JsonPatch

_FREE_THREADED = bool(sysconfig.get_config_var("Py_GIL_DISABLED"))


@pytest.mark.skipif(not _FREE_THREADED, reason="needs a free-threaded build")
def test_import_does_not_enable_the_gil() -> None:
    # In a subprocess: pytest's own plugins must not decide the result, and neither must
    # PYTHON_GIL, or lazy imports (3.15), which can leave the package unimported.
    ignored = ("PYTHON_GIL", "PYTHON_LAZY_IMPORTS")
    env = {name: value for name, value in os.environ.items() if name not in ignored}
    code = "import sys, pydantic_jsonpatcher; sys.exit(sys._is_gil_enabled())"
    subprocess.run([sys.executable, "-c", code], check=True, env=env)


def test_patches_can_be_built_and_parsed_in_threads() -> None:
    if _FREE_THREADED:
        # Otherwise no two threads run Python code at the same time.
        assert not sys._is_gil_enabled()  # type: ignore[attr-defined, unused-ignore]

    def round_trip(n: int) -> bool:
        patch = JsonPatch().add(f"/{n}", n).move("/a", from_="/b").remove(f"/{n}")
        # Compared with what this thread asked for: a patch with operations of another
        # thread is also equal to its own round trip.
        assert json.loads(patch.serialize()) == [
            {"op": "add", "path": f"/{n}", "value": n},
            {"op": "move", "path": "/a", "from": "/b"},
            {"op": "remove", "path": f"/{n}"},
        ]
        return JsonPatch.model_validate_json(patch.serialize()) == patch

    with ThreadPoolExecutor(max_workers=8) as pool:
        assert all(pool.map(round_trip, range(500)))
