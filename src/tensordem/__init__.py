"""PyTorch bonded-particle discrete element ice-breaking simulation.

The coupling_kernel subpackage is numpy-first and can be imported without torch.
Other modules require torch and are imported conditionally.
"""

# Try to import torch-dependent modules; if torch is unavailable (missing or
# failing to initialize, e.g. a broken device backend on a torch-free host),
# skip them so the package stays importable.
_TORCH_AVAILABLE = True
try:
    import torch  # noqa: F401
except Exception:  # ImportError or backend RuntimeError
    _TORCH_AVAILABLE = False

if _TORCH_AVAILABLE:
    from .dem import DEMConfig, IceDEM
    from .diff import DiffParams, Rollout
    from .clump import (
        Clump,
        ClumpGeometryError,
        ClumpOverlapError,
        ClumpTopologyError,
        SphereMember,
        double_sphere_clump,
        double_sphere_inertia_analytic,
        double_sphere_mass_analytic,
        lens_moments,
        mass_properties_by_voxel,
        sphere_moments,
        union_moments,
    )
    from .clump_dynamics import (
        ClumpBody,
        ClumpContact,
        ContactConfig as ClumpContactConfig,
        PlaneContact,
        SphereObstacle,
        effective_mass_along,
        quaternion_from_axis_angle,
        quaternion_multiply,
        quaternion_to_matrix,
        restitution_to_damping_ratio,
    )
    from .dem3d import DEM3DConfig, IceDEM3D
    from .buoyancy_wet import (
        WetCouplingConfig,
        WaveForceConfig,
        compute_buoyancy_force,
        compute_wet_drag_force,
        compute_wet_forces,
        compute_wave_force,
        compute_all_wet_forces,
        submerged_fraction_tensor,
        submerged_fraction_sphere_tensor,
        wetted_area,
        wetted_area_sphere,
        wetted_perimeter,
        wetted_area_tensor,
        wetted_area_sphere_tensor,
        wave_kinematics,
        wave_elevation,
        solve_floating_equilibrium,
        heave_restoring_stiffness,
        metacentric_height,
        verify_buoyancy_force,
    )
    from .contact_tangential import (
        TangentialContactConfig,
        advance_tangential_contact,
        compute_tangential_force,
        integrate_tangential_displacement,
        project_tangential_displacement,
        reset_tangential_displacement,
        restitution_to_damping,
        damping_to_restitution,
        saturation_displacement,
        tangential_cycle_dissipated_work,
    )
    from .contact_impact import (
        ImpactAnalytic,
        PairImpactResult,
        clamped_restitution,
        impact_analytic,
        pair_impact,
        restitution_to_damping_clamped,
        rk4_clamped_restitution,
        unclamped_restitution,
    )
    from .contact_restitution import (
        clamped_restitution_ratio,
        classic_restitution_ratio,
        damping_for_target_restitution,
        measure_dem3d_impact,
    )
    from .restitution import (
        RestitutionMeasurement,
        clamped_contact_restitution,
        contact_restitution,
        damping_for_clamped_restitution,
        damping_for_restitution,
        damping_ratio,
        measure_platen_restitution,
        platen_restitution,
        restitution_from_damping,
        restitution_from_damping_clamped,
    )
    from .dem_export import DemExport, Fragment, save_json, load_json, load_to_tensors
    from .fem_euler_bernoulli import (
        EulerBernoulliBeam,
        BeamConfig,
        beam_center_deflection_analytic,
        beam_center_deflection_static,
        beam_tip_deflection_analytic,
    )
    from .ice_steel_friction import (
        MU_CONSTANT_BASELINE,
        VALIDATION_GATE,
        FrictionAnchor,
        IceResistanceCase,
        IceSteelFrictionModel,
        attach_friction_field,
        dem_friction_probe,
        fit_ice_steel_friction,
        holdout_error_table,
        ice_resistance,
        negative_control_table,
        sensitivity_table,
    )

    __all__ = [
        "RestitutionMeasurement",
        "damping_ratio", "restitution_from_damping", "restitution_from_damping_clamped",
        "damping_for_restitution", "damping_for_clamped_restitution",
        "contact_restitution", "clamped_contact_restitution", "platen_restitution",
        "measure_platen_restitution",
        "DEMConfig", "IceDEM", "DEM3DConfig", "IceDEM3D", "DiffParams", "Rollout",
        "WetCouplingConfig", "WaveForceConfig", "compute_buoyancy_force", "compute_wet_drag_force",
        "compute_wet_forces", "compute_wave_force", "compute_all_wet_forces", "submerged_fraction_tensor",
        "submerged_fraction_sphere_tensor", "wetted_area", "wetted_area_sphere", "wetted_perimeter",
        "wetted_area_tensor", "wetted_area_sphere_tensor", "wave_kinematics", "wave_elevation",
        "solve_floating_equilibrium", "heave_restoring_stiffness", "metacentric_height", "verify_buoyancy_force",
        "TangentialContactConfig", "compute_tangential_force", "integrate_tangential_displacement", "restitution_to_damping",
        "damping_to_restitution", "advance_tangential_contact", "project_tangential_displacement", "reset_tangential_displacement",
        "saturation_displacement", "ImpactAnalytic", "PairImpactResult", "impact_analytic",
        "pair_impact", "unclamped_restitution", "clamped_restitution", "rk4_clamped_restitution",
        "restitution_to_damping_clamped", "DemExport", "Fragment", "save_json",
        "load_json", "load_to_tensors", "tangential_cycle_dissipated_work", "classic_restitution_ratio",
        "clamped_restitution_ratio", "damping_for_target_restitution", "measure_dem3d_impact",
        "EulerBernoulliBeam", "BeamConfig", "beam_center_deflection_analytic", "beam_center_deflection_static",
        "beam_tip_deflection_analytic",
        "IceSteelFrictionModel", "FrictionAnchor", "IceResistanceCase",
        "fit_ice_steel_friction", "holdout_error_table", "ice_resistance",
        "sensitivity_table", "negative_control_table", "dem_friction_probe",
        "attach_friction_field", "MU_CONSTANT_BASELINE", "VALIDATION_GATE",
    ]
else:
    # torch not available: only coupling_kernel (numpy-first) is accessible
    __all__ = []

# ice load on vertical structures (campaign p227w2-N04)
from . import ice_rubble_pileup_vertical  # noqa: E402,F401
from . import ice_structure_load  # noqa: E402,F401
