"""Only a wholly absent optional study archive may skip its regression checks."""
import os
import unittest

from uav_events import public_data


requires_studies = unittest.skipUnless(
    public_data.RESULTS.exists() or os.getenv("DUGVA_REQUIRE_ARCHIVES") == "1",
    "Optional docs/results/public_geolocation archive missing",
)
