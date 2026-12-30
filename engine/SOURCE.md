# Where this copy of the engine came from

`stratego/` is an exact copy of the `stratego/` folder on GitHub
(`brandonnassir/stratego`, branch `phase19`, commit `7da57f8`, October 14, 2026).

It plays the old rules exactly as before and adds the two new ones (no shuffling
over the same line, no endless chasing).

Don't edit files in here. To move to a newer engine, replace the whole
`stratego/` folder, update the commit above, and run the tests (see the README).

The bomb fix is not in this copy. It lives in `webapp2/bomb_fix.py`, because the
models trained before the fix still need the old behaviour.
