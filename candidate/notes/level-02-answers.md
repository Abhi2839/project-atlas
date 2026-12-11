# Level 2 Engineering Answers

1. **Black Box Design**:
   We stored structured engineering facts, debunked/outdated claims, key file pointers, and next actions in `candidate/black-box/handover.json` alongside a human-readable briefing in `candidate/black-box/handover.md`, and implemented an isomorphic `candidate/black-box/store.js` (`BLACK_BOX_STATUS.implemented = true`, `saveEntry`, `listEntries`, `queryEntries`, `exportHandover`) that reads/writes `handover.json` in Node.js and uses `/api/black-box` in the browser dashboard.

2. **Contradictions Caught**:
   First, `02_experiment_speed_cap.json` (`REC-02`) and `05_shift_beta_contradiction.md` claimed `speedScale` must never exceed `0.80`; inspecting `packages/robot-model/index.js` proved `ROBOT_MODEL.timing.maxSpeedScale = 1.0` (`1.2` only failed because it exceeded `1.0`). Second, `05_shift_beta_contradiction.md` blamed Station A's grasp failure on IK inaccuracy and proposed rewriting `packages/kinematics/index.js`; checking `06_raw_fault_trace.json` (`REC-06`) and `packages/simulation-engine/index.js` proved IK achieved `dXY = 9.4 mm <= 32 mm` and the failure was deterministic `GRIPPER_SLIP_FAULT` on attempt #1.

3. **Optimization Hypothesis & Result**:
   We targeted unnecessary `0.15 s` command / `0.25 s` linear ramp overheads, sub-`1.0` speed scales, slip-recovery lift/re-descend detours, and unrefined corridor waypoints. By planning swept-checked `move_joints` paths (`speedScale = 1.0`) directly to grasp and directly from grasp to `place_pos` (compensating held sensor-noise offset immediately after grasp), skipping redundant initial `open_gripper()` and post-release retract, and refining 1-waypoint detours via zero-simTime coordinate descent, validated average cycle time dropped from the initial Level 1 baseline `7.4677 s` (`10.5` cmds) to `3.8356 s` (`4–7` cmds, `0` collisions, `0.0 mm` XY error) — including cutting `efficiency_corridor` from `7.7759 s / 15.1235 rad` down to `3.8458 s / 7.3327 rad`.

4. **Trade-Offs & Continuity**:
   Direct joint-space grasp/place arcs, minimal `2 mm` release drop height, and coordinate-refined waypoints reduce spatial clearance margins around obstacles and platforms in exchange for large reductions in cycle time, joint travel, and path length, remaining safe because every segment passes full swept `checkCollision` verification. Using only `candidate/black-box/handover.md` and `handover.json`, a fresh session immediately knows all verified limits, debunked assumptions, and active controller files.
