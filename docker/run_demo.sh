#!/bin/bash
# Headless demo: paper example script + numerical checks + timing, then a pytest subset
# (three tests that take 1-5 min each on this CPU are deselected; run the full suite
# with the command in the header of docker/Dockerfile.icra2021).
cd /tmp
python /rtb/docker/icra2021_demo.py /rtb/examples/icra2021.py; d=$?
echo "[demo] running pytest subset (kinematics, IK, dynamics, models, trajectories, collision)"
pytest -q -p no:cacheprovider --timeout=600 -m "not slow" \
    /rtb/tests/test_ETS.py /rtb/tests/test_IK.py /rtb/tests/test_DHRobot.py \
    /rtb/tests/test_ERobot.py /rtb/tests/test_models.py /rtb/tests/test_trajectory.py \
    /rtb/tests/test_jacob.py /rtb/tests/test_collision.py /rtb/tests/test_fknm.py \
    -k "not test_ik_lm_failure_returns_compact_q and not test_IK_GN3 and not test_catalog" 2>&1 | tail -8
p=${PIPESTATUS[0]}
if [ $d -eq 0 ] && [ $p -eq 0 ]; then echo "[demo] RESULT: PASS"; else echo "[demo] RESULT: FAIL (demo=$d pytest=$p)"; fi
