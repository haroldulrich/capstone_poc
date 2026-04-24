#!/usr/bin/env python3
"""Merge rooms -- combine adjacent rooms sharing a wall.

STUB -- not yet implemented. Will detect shared walls between
room meshes and merge them into a single connected mesh,
removing duplicate wall faces.

Usage (future):
    python utils/merge_rooms.py room1.ply room2.ply --output merged.ply
"""

# TODO: Implement room merging
# Algorithm:
# 1. Load both room meshes
# 2. Detect shared wall (faces within threshold distance + similar normal)
# 3. Remove duplicate faces on the shared wall
# 4. Merge vertex lists, remap face indices
# 5. Optionally cut a doorway opening in the shared wall
# 6. Output merged mesh

print("merge_rooms.py -- STUB: not yet implemented")
