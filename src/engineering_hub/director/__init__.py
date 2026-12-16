"""Director: one schedule and one review queue over the agents.

- :mod:`queue` holds what agents propose (journal writes, reports).
- :mod:`gate` is where agent writes into your notes are routed into the queue.
- :mod:`apply` writes an accepted item without clobbering an open buffer.
- :mod:`jobs` runs the read-only vault commands on a timer.

Nothing in this package edits a note except :func:`apply.apply_item`, which
runs only when you accept an item (or for text you already approved).
"""
