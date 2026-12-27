import unittest

from .benchmark import synthetic_fixture
from .models import ALGORITHMS, FEATURE_SCHEMA, _point_dict
from .profile_lab import angular_errors, compare_profile


class ProfileLabTests(unittest.TestCase):
    def test_extent_and_reference_geometry(self):
        angles = angular_errors([[.5, .5], [.5, .5]], [[1, .5], [.5, .5]], [1000, 500, 500])
        self.assertAlmostEqual(angles[0], 45.)
        self.assertAlmostEqual(angles[1], 0.)
        with self.assertRaises(ValueError):
            angular_errors([[0., 0.]], [[1., 0.]], [300, 250, 0])

    def test_aggregate_only_and_disjoint_checks(self):
        training, checks = synthetic_fixture()
        data = {"version": 2, "schema": FEATURE_SCHEMA, "current": {
            "screen_size": [1200, 800], "training": list(map(_point_dict, training)),
            "verification": list(map(_point_dict, checks)),
        }}
        result = compare_profile(data, [500, 300, 600])
        self.assertEqual(set(result["algorithms"]), set(ALGORITHMS))
        self.assertGreater(result["algorithms"]["pose"]["mean_angle_deg"], 0.)
        self.assertNotIn("frames", str(result))
        self.assertNotIn("jitter_px", str(result))
        data["current"]["verification"].append(data["current"]["training"][0])
        with self.assertRaises(ValueError):
            compare_profile(data)
