# Undervisited Radar

An offline forecaster for make.fun's "Undervisited Radar: Rank the Next
Roblox Breakout" bounty. For each simulated snapshot it ranks the games
under 25,000 visits most likely to pass 100,000 visits within 30 days.

`main.py` (Python 3.13, standard library only) reads the case file from
`/input/<id>.in` and writes `{"ranked": [...]}` to `/output/<id>.out`.
It combines two gradient-boosted tree ensembles fitted on the contest's
12 public practice snapshots (a breakout classifier and a 30-day gain
regression, parameters in `model.json`), a week-level calibration from
the snapshot's platform drift, and an exact expected-score choice of
the shortlist length under the contest's rank-weighted scoring.
