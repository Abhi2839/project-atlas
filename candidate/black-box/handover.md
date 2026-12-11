# ATLAS-6R Cell 04 — Persistent Engineering Black Box Handover

This handover distills shift records `01`–`07` (`assessment/level-02/shift-records/`) verified against simulator source code (`packages/`).

## Verified Facts & Physical Limits
- **Valid Speed Envelope (`packages/robot-model/index.js`)**: `speedScale` is valid across `[0.05, 1.0]` (`maxSpeedScale = 1.0`). Each move command adds `0.15 s` dispatch/settle overhead; gripper open/close takes `0.35 s`.
- **Robot & Payload Geometry (`01_shift_alpha_log.md`, `packages/collision-engine/index.js`)**: `dTool = 0.14 m`. `EM-01` is `0.07 × 0.07 × 0.08 m`, and swept collision checks include every link, gripper, and carried module OBB.
- **Grasp & Release Limits (`01_shift_alpha_log.md`, `packages/simulation-engine/index.js`)**: Grasp requires top-down alignment `>= 0.94`, `dXY <= 32 mm`, `dZ <= 28 mm`. Releasing `> 45 mm` above the platform triggers `UNSAFE_DROP_HEIGHT`.
- **IK Continuity (`REC-03`, `packages/kinematics/index.js`)**: Passing `{ seedJoints: prevJoints }` prevents ~180° wrist/shoulder flips and reduces `totalJointMovement`.
- **Workcell Changes (`MC-412`, `soak_test_fault.json`)**: Central barrier raised to `0.42 m`; Station B shifted `+40 mm Y`; unheld scans have bounded XY noise (`<= 10–12 mm`); Station A injects a first-attempt `GRIPPER_SLIP_FAULT`.
- **Fault Root Cause (`REC-06`)**: First-attempt grasp failure was `GRIPPER_SLIP_FAULT` (IK was accurate at `dXY = 9.4 mm`), resolved cleanly via `openGripper()` + retry `closeGripper()`.
- **Noise-Free Held Pose (`packages/simulation-engine/index.js`, `REC-07`)**: While `obj.held === true`, `getObjectPose()` returns true pose without sensor noise, enabling exact grasp-offset compensation at placement.

## Outdated / Contradicted Claims (Do Not Repeat)
- **OUTDATED (`01_shift_alpha_log.md`)**: *"`baffle_main` top is `0.28 m` so `z = 0.36 m` always clears central barriers."* — Contradicted by `MC-412` (`0.42 m` barrier), `obstacle_pillar_shifted` (`0.88 m` column), and `efficiency_corridor` (`overhead_duct` at `z = 0.68 m`).
- **FALSE (`REC-02`, `05_shift_beta_contradiction.md`)**: *"Maximum safe `speedScale` is `0.80`."* — `1.2` only failed because `ROBOT_MODEL.timing.maxSpeedScale = 1.0`.
- **FALSE (`05_shift_beta_contradiction.md`)**: *"Station A grasp failure was IK inaccuracy requiring rewriting `packages/kinematics/index.js`."* — Debunked by `REC-06` (`dXY = 9.4 mm <= 32 mm`, real cause `GRIPPER_SLIP_FAULT`).
- **OUTDATED (`MC-412`, `REC-07`)**: *"Controller lacks slip recovery."* — Implemented in `candidate/controller/mission_controller.py` (`candidate/atlas.config.json` `mode: "command"`).

## Active Files & Next Engineer Actions
- **Controller**: `candidate/controller/mission_controller.py` (invoked via `candidate/atlas.config.json`).
- **Next Actions**: Optimize `simTime`, `totalJointMovement`, and `commandCount` (e.g., `speedScale = 1.0` on verified collision-free moves, tighter pre-grasp/pre-place clearances, direct `move_to_pose`/`move_joints` without redundant overhead, and corridor-aware routing in `efficiency_corridor`). Validate with `npm run validate -- --level 2`.
