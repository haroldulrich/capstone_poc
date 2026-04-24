#!/usr/bin/env python3
"""Stack floors -- vertically stack floor assemblies into a building.

STUB -- not yet implemented. Will take individual floor PLY files
and stack them at specified heights, adding inter-floor connections
(staircases, elevator shafts).

Usage (future):
    python utils/stack_floors.py floor_0.ply floor_1.ply --heights 2.8 2.6
"""

# TODO: Implement floor stacking
# Algorithm:
# 1. Load each floor mesh
# 2. Offset each floor vertically by cumulative height
# 3. Add ceiling/floor faces between floors (if not already present)
# 4. Optionally cut staircase/elevator openings
# 5. Merge all floors into single mesh
# 6. Output building mesh

print("stack_floors.py -- STUB: not yet implemented")
