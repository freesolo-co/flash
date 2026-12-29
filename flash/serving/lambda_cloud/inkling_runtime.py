"""Entrypoint for the pinned sm90 training image; never run on the shared serving ABI."""

import os
import sys
import tempfile

from flash.engine.worker.train.sft.setup.inkling import provision_inkling_runtime


def main():
    python, _ = provision_inkling_runtime(
        sys.executable, tempfile.mkdtemp(prefix="inkling-serve-"), worker=True
    )
    os.execv(python, [python, "-m", "flash.serving.lambda_cloud.worker"])


if __name__ == "__main__":
    main()
