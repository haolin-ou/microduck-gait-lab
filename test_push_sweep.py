from push_sweep import CASES, recovery_seconds

assert len(CASES) == len(set(CASES)) == 24
assert {t for _, _, t in CASES} == {0.5, 1.0, 1.5}
assert {(axis, speed) for axis, speed, _ in CASES} == {
    (axis, speed) for axis in ("x", "y") for speed in (-.4, -.25, .25, .4)
}
stable = (0.01, 0.02, 0.04, 0.998)
unstable = (0.2, 0.2, 0.3, 0.8)
assert recovery_seconds([unstable] * 10 + [stable] * 10, .02) == .4
assert recovery_seconds([stable] * 9, .02) is None
assert recovery_seconds([unstable] * 50, .02) is None
assert recovery_seconds([stable] * 10, .02) == .2
print("Sweep matrix and recovery tests passed")
