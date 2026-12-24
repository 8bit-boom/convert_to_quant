"""Marker: the W6A8 learned loop honors fast_math, loss_sync_batch and compile_loop.

Front ends import this to check before passing --fast_math to a W6A8 run, which
failed with a dtype mismatch on the mixed-precision path in earlier versions.
"""
