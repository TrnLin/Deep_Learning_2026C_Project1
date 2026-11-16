"""Project 1 (COSC3007) modelling package.

The notebooks import from here so that every experiment shares one split, one junk detector and one
measurement procedure. The code on the final model's path (config, data, junk, the chosen model builder,
training, predict_fn) is kept free of notebook globals so it can be inlined into the reduced notebook's
Cell 1. See decision/ADR-modular-package-and-cell1-export.md.
"""
