"""Weight-path resolution shared by every stage.

All weights live under one root with a fixed layout (see README). The root comes
from a ``--weights_dir`` argument or the ``OIIE_WEIGHTS`` environment variable.
There is no default location.
"""

import os
from pathlib import Path


def weights_dir(arg=None):
    """Return the weights root.

    Args:
        arg: Value of a ``--weights_dir`` argument, or None.

    Returns:
        ``Path(arg)`` if given, else ``Path(os.environ["OIIE_WEIGHTS"])``.

    Raises:
        RuntimeError: If neither ``arg`` nor ``OIIE_WEIGHTS`` is set.
    """
    root = arg or os.environ.get("OIIE_WEIGHTS")
    if not root:
        raise RuntimeError(
            "No weights directory: pass --weights_dir or set OIIE_WEIGHTS "
            "to the folder that holds the downloaded weights."
        )
    return Path(root)
