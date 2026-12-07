"""Add LIBERO Plus runtime packages without shadowing the DIDO environment."""

import os
import sys


extra_site_packages = os.environ.get("LIBERO_PLUS_SITE_PACKAGES", "")
if extra_site_packages and os.path.isdir(extra_site_packages):
    if extra_site_packages not in sys.path:
        sys.path.append(extra_site_packages)
