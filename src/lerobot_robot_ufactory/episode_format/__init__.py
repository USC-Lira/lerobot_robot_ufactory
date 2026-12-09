"""The lab robot dataset format, independent of any particular robot setup.

A collector for a setup supplies an adapter (what its streams mean) and a setup
file (its identifiers and calibration). Everything here, including the validator
and the ``uf-episode-inspect`` tool, works from the recorded metadata alone.
"""
