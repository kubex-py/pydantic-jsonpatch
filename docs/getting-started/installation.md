# Installation

pydantic-jsonpatch needs **Python 3.10–3.14** and **Pydantic 2.x**. Its runtime dependencies are `pydantic>=2.0,<3` and [pydantic-jsonpointer](https://pydantic-jsonpointer.codemageddon.me/).

!!! warning "Not on PyPI yet"

    Until the first release, install it from GitHub:

    ```shell
    uv add git+https://github.com/kubex-py/pydantic-jsonpatch
    # or
    pip install git+https://github.com/kubex-py/pydantic-jsonpatch
    ```

## Install

=== "uv"

    ```shell
    uv add pydantic-jsonpatch
    ```

=== "pip"

    ```shell
    pip install pydantic-jsonpatch
    ```

=== "poetry"

    ```shell
    poetry add pydantic-jsonpatch
    ```

=== "pdm"

    ```shell
    pdm add pydantic-jsonpatch
    ```

## Next steps

Continue to the [Quickstart](quickstart.md).
