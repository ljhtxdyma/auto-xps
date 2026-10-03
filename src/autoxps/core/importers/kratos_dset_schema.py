# SPDX-License-Identifier: LGPL-2.1-only
"""Verified DSET field subset adapted from Yohko/importtool.

Original author: Matthias Richter and importtool contributors.
Source: import_KratosDSET.ipf, commit 5b2f66081666fbfcbecaee0d7c3de1dc8d9b208e.
AutoXPS changes (2026-09-27): restrict definitions to fields present in the
verified public sample; represent definitions and source energies as Python
constants. See kratos_dset_NOTICE.txt and kratos_dset_LGPL-2.1.txt.
This component retains LGPL-2.1; it is not relicensed under Apache-2.0.
"""

FIELDS = {
    1: (3, 'Technique'),
    2: (3, 'Scan type'),
    3: (5, 'Spectrum scan start'),
    4: (5, 'Spectrum scan step size'),
    5: (6, 'Abscissa label'),
    6: (6, 'Abscissa units'),
    7: (5, 'Dwell time'),
    8: (6, 'Ordinate label'),
    9: (6, 'Ordinate units'),
    12: (34, 'Ordinate values'),
    37: (6, 'Acquisition name'),
    38: (3, 'State change type'),
    42: (5, 'Pass energy'),
    99: (3, '# Sweeps completed'),
    151: (6, 'Date Acquired'),
    3001: (5, 'start x coord'),
    3002: (5, 'start y coord'),
    3005: (5, 'Full Scale Deflection X'),
    3006: (5, 'Full Scale Deflection Y'),
    3009: (3, 'Real time display data index'),
    3011: (3, 'Energy/line scan # steps'),
    3013: (33, 'Enabled detectors'),
    3016: (3, 'Save data flag'),
    3017: (3, 'Sum sweeps flag'),
    3045: (3, 'Type Of Analyser'),
    3046: (3, 'Analyser Scan Mode'),
    3047: (3, 'Analyser Pass Energy'),
    3049: (3, 'HSA Lens Mode'),
    3073: (3, 'Tuning Mode Flag'),
    3074: (5, 'Reference Energy'),
    3075: (5, 'Max - Min Counts at Reference Energy'),
    3076: (5, 'Half-Width at Reference Energy'),
    3077: (5, 'Peak Area at Reference Energy'),
    3078: (5, 'Intensity at Reference Energy'),
    3080: (3, 'Xray Reference Energy'),
    3088: (5, 'Stage X Position'),
    3089: (5, 'Stage Y Position'),
    3090: (5, 'Stage Z Position'),
    3102: (3, 'Active Analyser Type'),
    3112: (5, 'Work function'),
    3113: (6, 'Chemical symbol or formula'),
    3114: (6, 'Transition or charge state'),
    3179: (5, 'Sample Bias'),
    3190: (3, 'NICPU X-ray Gun Filament'),
    3191: (3, 'NICPU X-ray Gun Active Anode Material'),
    3192: (5, 'NICPU X-ray Gun Emission Current'),
    3193: (5, 'NICPU X-ray Gun Anode HT Voltage'),
    3194: (5, 'NICPU X-ray Gun Focus Voltage'),
    3244: (3, 'Origin of platen'),
    3245: (3, 'Type of platen'),
    3247: (5, 'NICPU X-ray Gun Suppressor or Bias Voltage'),
    3279: (5, 'State Change Delay Time'),
    3282: (6, 'Descriptor for aperture size used in acquisition'),
    3283: (6, 'Descriptor for iris position used in acquisition'),
    3290: (6, 'Vision Software Version'),
    5587: (0, 'Transmission Function Object (ke,t)'),
    5615: (35, 'Transmission Function Kinetic Energy'),
    5616: (35, 'Transmission Function Value'),
}

# The energy-reference enum is metadata, never an implicit Al fallback.
ENERGY_REFERENCES = {
    0: ("Mg", 1253.60), 1: ("Al", 1486.61), 2: ("K.E.", 0.0),
    3: ("Ag", 2984.20), 4: ("He I", 21.21), 5: ("He II", 40.80),
    6: ("Zr", 2042.40), 7: ("Ti", 4510.0), 8: ("Al (Mono)", 1486.69),
}
