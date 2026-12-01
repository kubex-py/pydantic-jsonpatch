from __future__ import annotations

import subprocess
import sys
import sysconfig
from concurrent.futures import ThreadPoolExecutor

import pytest

from pydantic_jsonpatcher import JsonPatch


@pytest.mark.skipif(
    not sysconfig.get_config_var("Py_GIL_DISABLED"),
    reason="needs a free-threaded build",
)
def test_import_does_not_enable_the_gil() -> None:
    # In a subprocess: pytest's own plugins must not decide the result.
    code = "import sys, pydantic_jsonpatcher; sys.exit(sys._is_gil_enabled())"
    subprocess.run([sys.executable, "-c", code], check=True)


def test_patches_can_be_built_and_parsed_in_threads() -> None:
    def round_trip(n: int) -> bool:
        patch = JsonPatch().add(f"/{n}", n).move("/a", from_="/b").remove(f"/{n}")
        return JsonPatch.model_validate_json(patch.serialize()) == patch

    with ThreadPoolExecutor(max_workers=8) as pool:
        assert all(pool.map(round_trip, range(500)))
