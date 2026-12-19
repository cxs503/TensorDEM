#!/usr/bin/env python3
"""Probe: find a fast geometry that shows the pre-consol effect on mu_macro.

The V2 benchmark (m33413) needs a regression test that fails before the fix
(pre-consol 8000 Pa over-compacts the bed, mu_macro > 0.42) and passes after
(no pre-consol, mu_macro in the GDR MiDi band 0.36-0.40).  This probe scans
box sizes / settle times to find a geometry that (a) runs in < 2 min and
(b) shows a measurable mu_macro difference between pre_consol=None and
pre_consol=8000 Pa at mu_p=0.5, sigma=4000 Pa.
"""
import sys, time, json
sys.path.insert(0, 'src')
from tensordem.shear_cell import ShearCellCase, prepare_bed, simulate_shear_cell

def run(box, settle_max, pre_consol, mu=0.5, strain_target=0.2):
    bw, bd, bh = box
    c = ShearCellCase(
        mu=mu, mu_rolling=0.05, seed=6107,
        consol_time=0.01, settle_max_time=settle_max, settle_time=0.005,
        shear_strain_target=strain_target, shear_strain_max=0.6,
        normal_stress=4000.0, stationarity_tol=0.15, stationarity_stop=True,
        stationarity_check_every=200, tangential_damping_match_normal=True,
        wall_spin_friction=True, sample_mode='block',
        pre_consol_stress=pre_consol, pre_consol_mode='fixed',
        box_width=bw, box_depth=bd, fill_height=bh)
    t0 = time.time()
    bed = prepare_bed(c)
    out = simulate_shear_cell(c, bed=bed)
    return {
        'mu_macro': out['mu_macro'], 'valid': out['valid'],
        'strain': out['shear_strain_reached'], 'secs': time.time()-t0,
        'n': bed['n_particles'], 'packing': bed['packing_fraction'],
        'stop': out['shear_stop_reason'][:40],
    }

if __name__ == '__main__':
    boxes = [
        (0.05, 0.04, 0.05),   # ~95 particles
        (0.06, 0.048, 0.06),  # ~165 particles
        (0.08, 0.064, 0.08),  # ~390 particles (INVERSE box)
    ]
    for box in boxes:
        for sm in (0.05, 0.1, 0.2):
            try:
                r0 = run(box, sm, None)
                r1 = run(box, sm, 8000.0)
                print('box=%s settle_max=%.2f n=%d: '
                      'no-pre=%s pre8000=%s dmu=%.4f (%.1f s)'
                      % (box, sm, r0['n'],
                         '%.4f' % r0['mu_macro'], '%.4f' % r1['mu_macro'],
                         r1['mu_macro'] - r0['mu_macro'],
                         max(r0['secs'], r1['secs'])))
            except Exception as e:
                print('box=%s settle_max=%.2f: ERROR %s' % (box, sm, e))
