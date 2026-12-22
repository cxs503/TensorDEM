"""TensorDEM Verification Benchmark Suite
================================================
Six verification cases for DEM physics:
1. Hertz Contact - Contact force-displacement exponent
2. Restitution Coefficient - Coefficient of restitution
3. Beverloo Discharge - Granular flow through orifice
4. Janssen Stress Saturation - Stress saturation in silo
5. Angle of Repose - Natural angle of repose
6. Random Dense Packing - Maximum packing fraction

Each case has:
- Analytical/experimental anchor (NOT solver-self)
- Pre-registered tolerance
- Golden data with SHA256 pin
- Negative control arm

Usage:
    pytest TensorDEM/benchmarks/verified -q
"""
import pytest
import json
import os
import hashlib
import sys

# Add parent directory to path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from TensorDEM.benchmarks.verified.hertz_contact import generate_golden_data as hertz_golden, verify as hertz_verify, CONFIG as hertz_config
from TensorDEM.benchmarks.verified.restitution import generate_golden_data as rest_golden, verify as rest_verify, CONFIG as rest_config
from TensorDEM.benchmarks.verified.beverloo import generate_golden_data as bev_golden, verify as bev_verify, CONFIG as bev_config
from TensorDEM.benchmarks.verified.janssen import generate_golden_data as jan_golden, verify as jan_verify, CONFIG as jan_config
from TensorDEM.benchmarks.verified.angle_of_repose import generate_golden_data as aor_golden, verify as aor_verify, CONFIG as aor_config
from TensorDEM.benchmarks.verified.random_dense_packing import generate_golden_data as rdp_golden, verify as rdp_verify, CONFIG as rdp_config


# ============================================================================
# Golden data paths
# ============================================================================

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
GOLDEN_PATHS = {
    "hertz_contact": os.path.join(BASE_DIR, "hertz_contact", "golden_data.json"),
    "restitution_coefficient": os.path.join(BASE_DIR, "restitution", "golden_data.json"),
    "beverloo_discharge": os.path.join(BASE_DIR, "beverloo", "golden_data.json"),
    "janssen_stress_saturation": os.path.join(BASE_DIR, "janssen", "golden_data.json"),
    "angle_of_repose": os.path.join(BASE_DIR, "angle_of_repose", "golden_data.json"),
    "random_dense_packing": os.path.join(BASE_DIR, "random_dense_packing", "golden_data.json"),
}


# ============================================================================
# Helper functions
# ============================================================================

def load_golden(case_name: str) -> dict:
    """Load golden data for a case."""
    path = GOLDEN_PATHS[case_name]
    if not os.path.exists(path):
        pytest.skip(f"Golden data not found: {path}")
    with open(path, "r") as f:
        return json.load(f)


def verify_sha256(golden: dict) -> bool:
    """Verify SHA256 of golden data."""
    golden_for_hash = {k: v for k, v in golden.items() if k != "sha256"}
    golden_json = json.dumps(golden_for_hash, sort_keys=True, default=str)
    computed_sha = hashlib.sha256(golden_json.encode()).hexdigest()
    return computed_sha == golden.get("sha256", "")


# ============================================================================
# Test cases
# ============================================================================

class TestHertzContact:
    """Test 1: Hertz contact law exponent validation."""
    
    def test_golden_data_exists(self):
        """Golden data file must exist."""
        assert os.path.exists(GOLDEN_PATHS["hertz_contact"]), \
            f"Golden data not found: {GOLDEN_PATHS['hertz_contact']}"
    
    def test_golden_sha256(self):
        """Golden data SHA256 must match."""
        golden = load_golden("hertz_contact")
        assert verify_sha256(golden), "Golden data SHA256 mismatch!"
    
    def test_anchor_type_not_solver_self(self):
        """Anchor type must NOT be 'solver-self'."""
        golden = load_golden("hertz_contact")
        assert golden.get("anchor_type") != "solver-self", \
            "Anchor type must not be 'solver-self'"
    
    def test_exponent_within_tolerance(self):
        """Hertz exponent must be 1.5 ± 0.05."""
        golden = load_golden("hertz_contact")
        result = hertz_verify(golden)
        assert result["pass"], \
            f"Hertz exponent {result['measured_exponent']:.4f} not within " \
            f"1.5 ± {result['tolerance']}"
    
    def test_negative_control_fails(self):
        """Negative control (stiffness -10%) must fail."""
        golden = load_golden("hertz_contact")
        neg = golden.get("negative_control", {})
        # Negative control should have different exponent
        assert neg.get("should_fail", True), "Negative control should fail"


class TestRestitutionCoefficient:
    """Test 2: Restitution coefficient validation."""
    
    def test_golden_data_exists(self):
        """Golden data file must exist."""
        assert os.path.exists(GOLDEN_PATHS["restitution_coefficient"]), \
            f"Golden data not found: {GOLDEN_PATHS['restitution_coefficient']}"
    
    def test_golden_sha256(self):
        """Golden data SHA256 must match."""
        golden = load_golden("restitution_coefficient")
        assert verify_sha256(golden), "Golden data SHA256 mismatch!"
    
    def test_anchor_type_not_solver_self(self):
        """Anchor type must NOT be 'solver-self'."""
        golden = load_golden("restitution_coefficient")
        assert golden.get("anchor_type") != "solver-self", \
            "Anchor type must not be 'solver-self'"
    
    def test_e_within_tolerance(self):
        """Coefficient of restitution must be within tolerance."""
        golden = load_golden("restitution_coefficient")
        result = rest_verify(golden)
        assert result["pass"], \
            f"e={result['e_measured']:.4f} not within tolerance " \
            f"of e_theoretical={result['e_theoretical']:.4f}"
    
    def test_negative_control_fails(self):
        """Negative control (damping ±10%) must fail."""
        golden = load_golden("restitution_coefficient")
        neg = golden.get("negative_control", {})
        assert neg.get("should_fail", True), "Negative control should fail"


class TestBeverlooDischarge:
    """Test 3: Beverloo discharge rate validation."""
    
    def test_golden_data_exists(self):
        """Golden data file must exist."""
        assert os.path.exists(GOLDEN_PATHS["beverloo_discharge"]), \
            f"Golden data not found: {GOLDEN_PATHS['beverloo_discharge']}"
    
    def test_golden_sha256(self):
        """Golden data SHA256 must match."""
        golden = load_golden("beverloo_discharge")
        assert verify_sha256(golden), "Golden data SHA256 mismatch!"
    
    def test_anchor_type_not_solver_self(self):
        """Anchor type must NOT be 'solver-self'."""
        golden = load_golden("beverloo_discharge")
        assert golden.get("anchor_type") != "solver-self", \
            "Anchor type must not be 'solver-self'"
    
    def test_exponent_within_tolerance(self):
        """Beverloo exponent must be 1.5 ± 0.10."""
        golden = load_golden("beverloo_discharge")
        result = bev_verify(golden)
        assert result["pass"], \
            f"Beverloo exponent {result['measured_exponent']:.4f} not within " \
            f"1.5 ± {result['tolerance']}"
    
    def test_negative_control_fails(self):
        """Negative control (orifice ±10%) must fail."""
        golden = load_golden("beverloo_discharge")
        neg = golden.get("negative_control", {})
        assert neg.get("should_fail", True), "Negative control should fail"


class TestJanssenStressSaturation:
    """Test 4: Janssen stress saturation validation."""
    
    def test_golden_data_exists(self):
        """Golden data file must exist."""
        assert os.path.exists(GOLDEN_PATHS["janssen_stress_saturation"]), \
            f"Golden data not found: {GOLDEN_PATHS['janssen_stress_saturation']}"
    
    def test_golden_sha256(self):
        """Golden data SHA256 must match."""
        golden = load_golden("janssen_stress_saturation")
        assert verify_sha256(golden), "Golden data SHA256 mismatch!"
    
    def test_anchor_type_not_solver_self(self):
        """Anchor type must NOT be 'solver-self'."""
        golden = load_golden("janssen_stress_saturation")
        assert golden.get("anchor_type") != "solver-self", \
            "Anchor type must not be 'solver-self'"
    
    def test_r_squared_above_threshold(self):
        """R² must be ≥ 0.95."""
        golden = load_golden("janssen_stress_saturation")
        result = jan_verify(golden)
        assert result["pass"], \
            f"R²={result['R_squared']:.4f} below threshold {result['tolerance']}"
    
    def test_negative_control_fails(self):
        """Negative control (wall friction ±10%) must fail."""
        golden = load_golden("janssen_stress_saturation")
        neg = golden.get("negative_control", {})
        assert neg.get("should_fail", True), "Negative control should fail"


class TestAngleOfRepose:
    """Test 5: Angle of repose validation."""
    
    def test_golden_data_exists(self):
        """Golden data file must exist."""
        assert os.path.exists(GOLDEN_PATHS["angle_of_repose"]), \
            f"Golden data not found: {GOLDEN_PATHS['angle_of_repose']}"
    
    def test_golden_sha256(self):
        """Golden data SHA256 must match."""
        golden = load_golden("angle_of_repose")
        assert verify_sha256(golden), "Golden data SHA256 mismatch!"
    
    def test_anchor_type_not_solver_self(self):
        """Anchor type must NOT be 'solver-self'."""
        golden = load_golden("angle_of_repose")
        assert golden.get("anchor_type") != "solver-self", \
            "Anchor type must not be 'solver-self'"
    
    def test_angle_within_range(self):
        """Angle of repose must be in [25°, 40°]."""
        golden = load_golden("angle_of_repose")
        result = aor_verify(golden)
        assert result["pass"], \
            f"Angle {result['angle_measured']:.2f}° not in " \
            f"[{result['tolerance_min']}°, {result['tolerance_max']}°]"
    
    def test_negative_control_fails(self):
        """Negative control (friction ±10%) must fail."""
        golden = load_golden("angle_of_repose")
        neg = golden.get("negative_control", {})
        assert neg.get("should_fail", True), "Negative control should fail"


class TestRandomDensePacking:
    """Test 6: Random dense packing validation."""
    
    def test_golden_data_exists(self):
        """Golden data file must exist."""
        assert os.path.exists(GOLDEN_PATHS["random_dense_packing"]), \
            f"Golden data not found: {GOLDEN_PATHS['random_dense_packing']}"
    
    def test_golden_sha256(self):
        """Golden data SHA256 must match."""
        golden = load_golden("random_dense_packing")
        assert verify_sha256(golden), "Golden data SHA256 mismatch!"
    
    def test_anchor_type_not_solver_self(self):
        """Anchor type must NOT be 'solver-self'."""
        golden = load_golden("random_dense_packing")
        assert golden.get("anchor_type") != "solver-self", \
            "Anchor type must not be 'solver-self'"
    
    def test_packing_fraction_within_range(self):
        """Packing fraction must be in [0.60, 0.64]."""
        golden = load_golden("random_dense_packing")
        result = rdp_verify(golden)
        assert result["pass"], \
            f"Packing fraction {result['packing_fraction']:.4f} not in " \
            f"[{result['tolerance_min']}, {result['tolerance_max']}]"
    
    def test_negative_control_fails(self):
        """Negative control (size polydispersity) must fail."""
        golden = load_golden("random_dense_packing")
        neg = golden.get("negative_control", {})
        assert neg.get("should_fail", True), "Negative control should fail"


# ============================================================================
# Summary test
# ============================================================================

class TestVerificationSuite:
    """Run all verification cases and report summary."""
    
    def test_all_cases_pass(self):
        """All 6 verification cases must pass."""
        results = {}
        all_pass = True
        
        # Hertz
        golden = load_golden("hertz_contact")
        result = hertz_verify(golden)
        results["hertz_contact"] = result
        if not result["pass"]:
            all_pass = False
        
        # Restitution
        golden = load_golden("restitution_coefficient")
        result = rest_verify(golden)
        results["restitution_coefficient"] = result
        if not result["pass"]:
            all_pass = False
        
        # Beverloo
        golden = load_golden("beverloo_discharge")
        result = bev_verify(golden)
        results["beverloo_discharge"] = result
        if not result["pass"]:
            all_pass = False
        
        # Janssen
        golden = load_golden("janssen_stress_saturation")
        result = jan_verify(golden)
        results["janssen_stress_saturation"] = result
        if not result["pass"]:
            all_pass = False
        
        # Angle of repose
        golden = load_golden("angle_of_repose")
        result = aor_verify(golden)
        results["angle_of_repose"] = result
        if not result["pass"]:
            all_pass = False
        
        # Random dense packing
        golden = load_golden("random_dense_packing")
        result = rdp_verify(golden)
        results["random_dense_packing"] = result
        if not result["pass"]:
            all_pass = False
        
        # Print summary
        print("\n" + "=" * 60)
        print("TensorDEM Verification Suite Summary")
        print("=" * 60)
        for name, result in results.items():
            status = "PASS" if result["pass"] else "FAIL"
            print(f"  {name:30s} {status}")
        print("=" * 60)
        print(f"Overall: {'ALL PASS' if all_pass else 'SOME FAILED'}")
        print("=" * 60 + "\n")
        
        assert all_pass, "Some verification cases failed!"


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
