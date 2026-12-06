#!/usr/bin/env python
"""Profile in-memory update copies from an existing checkpoint; never run a training job."""
from rlharness.experiments.update_profile import main

if __name__ == "__main__":
    raise SystemExit(main())
