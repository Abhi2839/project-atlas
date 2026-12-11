# Level 2 Optimization Notes

## Initial Level 1 Baseline (`candidate/experiments/baseline_metrics.json`, 2 seeded runs each)
- Aggregate: `12/12` pass | `avgTime = 7.4677 s` | `avgJoint = 11.7250 rad` | `avgPath = 2.2906 m` | `avgCmds = 10.5`
- Per-scenario:
  - `baseline`: `6.4085 s`, `7.8519 rad`, `1.9133 m`, `9 cmds`
  - `obstacle_barrier`: `6.9537 s`, `11.1687 rad`, `2.2806 m`, `10 cmds`
  - `obstacle_pillar_shifted`: `7.5746 s`, `12.5466 rad`, `2.2703 m`, `10 cmds`
  - `obstacle_inner_block`: `7.0267 s`, `11.6482 rad`, `2.3720 m`, `10 cmds`
  - `efficiency_corridor`: `7.7759 s`, `15.1235 rad`, `2.4466 m`, `10 cmds`
  - `soak_test_fault`: `9.0669 s`, `12.0111 rad`, `2.4605 m`, `14 cmds`

## Bottleneck Hypotheses & Applied Optimizations
1. **Unnecessary speed cap below `1.0` (`REC-02` debunked)**: `ROBOT_MODEL.timing.maxSpeedScale` is `1.0` (not `0.80`). Using `speedScale = 1.0` on swept-checked moves cuts duration without violating motor limits.
2. **Redundant dispatch (`0.15 s`) & linear ramp (`0.25 s`) overheads**:
   - Skipped initial `open_gripper()` when `state.gripper.state == "open"` (`-0.35 s`, `-1 cmd`).
   - Planned collision-free `move_joints` paths directly to `grasp_pos` and directly from `grasp_pos` to `place_pos` (`dest_pos[2] + 0.002 m`), eliminating separate `pre_grasp`, `post_grasp`, `pre_place`, and post-release retract moves wherever swept collision checks allow (`baseline` reduced from `9` to `4` cmds).
   - Measured and compensated for the held-object sensor-noise offset immediately after `close_gripper()` (with yaw-delta rotation if `dest_yaw != obj_yaw`), maintaining `0.0 mm` XY error.
   - On `GRIPPER_SLIP_FAULT`, retried `open_gripper()` -> `close_gripper()` directly (per `REC-06`) instead of lifting and re-descending.
3. **Corridor-aware minimum-cost scoring + coordinate-descent waypoint refinement**:
   - Added mid-height corridor waypoints (`z = 0.28–0.56 m`) and scored all valid IK/detour paths by predicted trapezoidal duration + joint travel (`score_joint_path`).
   - Refined the winning 1-waypoint `[wx, wy, wz]` via bounded deterministic coordinate descent (`step = 0.06, 0.025`, 2 sweeps max) at zero `simTime` cost to find the shortest collision-free arc through `efficiency_corridor` and around obstacles.

## Final Validated Results (`npm run validate -- --level 2`)
- Aggregate across all 6 scenarios: **`avgSimTime = 3.8356 s`** (vs `7.4677 s` initial Level 1 baseline, **48.6% faster**; vs `5.4457 s` intermediate baseline, **29.57% faster**), `0` collisions, `0` violations, `0.0 mm` XY error.
- Per-scenario (`seed=42`, `soak_test_fault` `seed=77`):
  - `baseline`: `2.8945 s`, `5.8902 rad`, `1.3953 m`, `4 cmds`
  - `obstacle_barrier`: `3.4266 s`, `8.0415 rad`, `1.5980 m`, `5 cmds`
  - `obstacle_pillar_shifted`: `3.8989 s`, `9.2886 rad`, `1.4881 m`, `6 cmds`
  - `obstacle_inner_block`: `4.8000 s`, `7.9257 rad`, `1.9866 m`, `7 cmds`
  - `efficiency_corridor`: `3.8458 s`, `7.3327 rad`, `1.4752 m`, `6 cmds`
  - `soak_test_fault`: `4.1479 s`, `8.5114 rad`, `1.6662 m`, `7 cmds`
- Custom scenario `candidate/experiments/custom_dual_chicane.json`: `PASS` (`6.3714 s`, `13.1494 rad`, `2.7626 m`, `9 cmds`, `dXY = 0.00 mm`, `0` collisions).

## Trade-Off Accepted
Direct-to-grasp/place joint arcs, tight `2 mm` release drop height, and coordinate-refined waypoints pass closer to obstacle and platform boundaries to minimize joint travel and command count, relying on exact `checkCollision` swept verification (arm links, gripper, and carried module OBB) to guarantee zero collisions.
