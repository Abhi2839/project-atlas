"""
PROJECT ATLAS — Python Candidate Mission Controller (Level 2 High-Efficiency)
"""

import math
import random
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "sdk" / "python"))

from atlas_client import AtlasClient  # noqa: E402

# ATLAS-6R joint velocity and acceleration limits (from packages/robot-model/index.js)
JOINT_MAX_VEL = [2.2, 2.0, 2.4, 3.2, 3.2, 4.0]
JOINT_MAX_ACC = [5.5, 5.0, 6.0, 8.0, 8.0, 10.0]
MOVE_OVERHEAD_S = 0.15


def get_target_object(env: dict, obj_id: str = "EM-01") -> dict:
    for obj in env.get("objects", []):
        if obj.get("id") == obj_id:
            return obj
    return env["objects"][0]


def solve_pose_ik_all(
    client: AtlasClient, position: list, yaw: float = 0.0, seed_joints: list = None
) -> list:
    pose = {"position": position, "yaw": yaw}
    options = {"seedJoints": seed_joints} if seed_joints is not None else {}
    res = client.solve_ik(pose, options)
    if not res.get("ok"):
        return []
    data = res.get("data", {})
    raw_solutions = data.get("allSolutions") or []
    solutions = []
    for sol in raw_solutions:
        joints = sol.get("joints") if isinstance(sol, dict) else sol
        if isinstance(joints, list) and len(joints) == 6:
            solutions.append(joints)
    if not solutions and isinstance(data.get("joints"), list):
        solutions = [data["joints"]]
    return solutions


def solve_pose_ik(
    client: AtlasClient, position: list, yaw: float = 0.0, seed_joints: list = None
):
    solutions = solve_pose_ik_all(client, position, yaw, seed_joints)
    return solutions[0] if solutions else None


def is_pose_clear(client: AtlasClient, joints: list, safety_margin: float = 0.0) -> bool:
    options = {"safetyMargin": safety_margin} if safety_margin > 0 else {}
    res = client.check_collision(joints, options)
    return bool(res.get("ok") and not res.get("data", {}).get("colliding", True))


def is_segment_clear(
    client: AtlasClient, from_joints: list, to_joints: list, safety_margin: float = 0.0
) -> bool:
    options = {"safetyMargin": safety_margin} if safety_margin > 0 else {}
    res = client.check_collision({"fromJoints": from_joints, "toJoints": to_joints}, options)
    return bool(res.get("ok") and not res.get("data", {}).get("colliding", True))


def joint_dist_sq(q_a: list, q_b: list) -> float:
    return sum((a - b) ** 2 for a, b in zip(q_a, q_b))


def estimate_segment_time(q_a: list, q_b: list, speed_scale: float = 1.0) -> float:
    """Estimate trapezoidal joint move duration + 0.15s command overhead."""
    max_t = 0.0
    for i in range(6):
        dq = abs(q_b[i] - q_a[i])
        if dq < 1e-9:
            continue
        v_max = JOINT_MAX_VEL[i] * speed_scale
        a_max = JOINT_MAX_ACC[i] * speed_scale
        d_accel = (v_max * v_max) / a_max
        if dq <= d_accel:
            t = 2.0 * math.sqrt(dq / a_max)
        else:
            t = (dq / v_max) + (v_max / a_max)
        if t > max_t:
            max_t = t
    return max_t + MOVE_OVERHEAD_S


def score_joint_path(start_joints: list, path: list, speed_scale: float = 1.0) -> float:
    """Lower is better: predicted simTime + joint travel tie-breaker."""
    total_time = 0.0
    total_joint = 0.0
    prev = start_joints
    for q in path:
        total_time += estimate_segment_time(prev, q, speed_scale)
        total_joint += sum(abs(b - a) for a, b in zip(prev, q))
        prev = q
    return total_time + 0.12 * total_joint


def shortcut_joint_path(client: AtlasClient, start_joints: list, path: list) -> list:
    """Greedily skip redundant intermediate waypoints when direct segments are clear."""
    if len(path) <= 1:
        return path
    full = [start_joints] + path
    result = []
    idx = 0
    while idx < len(full) - 1:
        next_idx = idx + 1
        for candidate_idx in range(len(full) - 1, idx + 1, -1):
            if is_segment_clear(client, full[idx], full[candidate_idx]):
                next_idx = candidate_idx
                break
        result.append(full[next_idx])
        idx = next_idx
    return result


def get_obstacle_extents(obs: dict) -> tuple:
    """Return (sx, sy, sz) bounding extents for both box and cylinder obstacles."""
    if "size" in obs and len(obs["size"]) >= 3:
        return (obs["size"][0], obs["size"][1], obs["size"][2])
    r = float(obs.get("radius", 0.05))
    h = float(obs.get("height", 0.2))
    return (2.0 * r, 2.0 * r, h)


def build_candidate_waypoints(
    start_pos: list, goal_pos: list, obstacles: list, workspace: dict
) -> tuple:
    """Generate dynamic 1-waypoint and 2-waypoint Cartesian detour candidates."""
    x_min = workspace.get("xMin", -0.75) + 0.08
    x_max = workspace.get("xMax", 0.85) - 0.08
    y_min = workspace.get("yMin", -0.80) + 0.08
    y_max = workspace.get("yMax", 0.80) - 0.08
    z_max = min(workspace.get("zMax", 1.15) - 0.08, 1.02)

    def clamp_wp(wp: list) -> list:
        return [
            max(x_min, min(x_max, wp[0])),
            max(y_min, min(y_max, wp[1])),
            max(0.08, min(z_max, wp[2])),
        ]

    mid_x = (start_pos[0] + goal_pos[0]) / 2.0
    mid_y = (start_pos[1] + goal_pos[1]) / 2.0
    max_z = max(start_pos[2], goal_pos[2])

    max_obs_top = 0.0
    for obs in obstacles:
        _, _, sz = get_obstacle_extents(obs)
        top = obs["position"][2] + sz * 0.5
        if top > max_obs_top:
            max_obs_top = top

    fly_z = min(z_max, max(max_z + 0.22, max_obs_top + 0.20, 0.58))

    candidates_1wp = [
        # Vertical approach/departure points above start or goal
        [goal_pos[0], goal_pos[1], goal_pos[2] + 0.09],
        [start_pos[0], start_pos[1], start_pos[2] + 0.09],
        # Low-arc & mid-height corridor points across varying X
        [mid_x, mid_y, 0.28],
        [mid_x, mid_y, 0.34],
        [mid_x, mid_y, 0.40],
        [mid_x, mid_y, 0.48],
        [mid_x, mid_y, 0.56],
        [mid_x - 0.12, mid_y, 0.32],
        [mid_x - 0.12, mid_y, 0.42],
        [mid_x - 0.20, mid_y, 0.36],
        [mid_x - 0.20, mid_y, 0.48],
        # High fly-overs
        [mid_x, mid_y, fly_z],
        [mid_x, mid_y, min(z_max, max_obs_top + 0.28)],
        [mid_x, mid_y, 0.80],
        # Lateral and outer detours
        [mid_x, mid_y + 0.26, max(max_z + 0.12, 0.32)],
        [mid_x, mid_y - 0.26, max(max_z + 0.12, 0.32)],
        [mid_x, mid_y + 0.40, max(max_z + 0.12, 0.36)],
        [mid_x, mid_y - 0.40, max(max_z + 0.12, 0.36)],
        [max(mid_x + 0.16, 0.52), mid_y, max(max_z + 0.12, 0.36)],
        [max(mid_x + 0.24, 0.62), mid_y, max(max_z + 0.12, 0.36)],
        [0.24, mid_y, max(max_z + 0.14, 0.44)],
    ]

    for obs in obstacles:
        ox, oy, oz = obs["position"]
        sx, sy, sz = get_obstacle_extents(obs)
        margin = 0.15
        candidates_1wp.extend(
            [
                [ox + sx * 0.5 + margin, oy, max(0.28, oz)],
                [ox - sx * 0.5 - margin, oy, max(0.28, oz)],
                [ox, oy + sy * 0.5 + margin, max(0.28, oz)],
                [ox, oy - sy * 0.5 - margin, max(0.28, oz)],
                [ox, oy, oz + sz * 0.5 + 0.16],
            ]
        )

    candidates_1wp = [clamp_wp(wp) for wp in candidates_1wp]

    candidates_2wp = [
        # Standard vertical clearance lift + vertical descent
        (
            clamp_wp([start_pos[0], start_pos[1], start_pos[2] + 0.10]),
            clamp_wp([goal_pos[0], goal_pos[1], goal_pos[2] + 0.10]),
        ),
    ]
    for z_h in [0.36, 0.46, 0.58, min(z_max, max_obs_top + 0.22)]:
        candidates_2wp.append(
            (
                clamp_wp([start_pos[0], start_pos[1], z_h]),
                clamp_wp([goal_pos[0], goal_pos[1], z_h]),
            )
        )
    for x_outer in [0.58, 0.66]:
        for z_h in [0.28, 0.42]:
            candidates_2wp.append(
                (
                    clamp_wp([x_outer, start_pos[1], z_h]),
                    clamp_wp([x_outer, goal_pos[1], z_h]),
                )
            )
    for y_off in [0.32, -0.32, 0.48, -0.48]:
        for z_h in [0.42, 0.62]:
            candidates_2wp.append(
                (
                    clamp_wp([start_pos[0], start_pos[1] + y_off * 0.5, z_h]),
                    clamp_wp([goal_pos[0], goal_pos[1] + y_off * 0.5, z_h]),
                )
            )

    return candidates_1wp, candidates_2wp


def eval_1wp_candidate(
    client: AtlasClient,
    start_joints: list,
    wp: list,
    goal_pos: list,
    goal_yaw: float,
) -> tuple:
    """Return (score, [wp_joints, goal_joints]) for best valid IK pairing, or (inf, None)."""
    best_cand = None
    best_sc = float("inf")
    for wp_joints in solve_pose_ik_all(client, wp, goal_yaw, seed_joints=start_joints):
        if not is_pose_clear(client, wp_joints):
            continue
        if not is_segment_clear(client, start_joints, wp_joints):
            continue
        for goal_joints in solve_pose_ik_all(client, goal_pos, goal_yaw, seed_joints=wp_joints):
            if is_pose_clear(client, goal_joints) and is_segment_clear(
                client, wp_joints, goal_joints
            ):
                cand = [wp_joints, goal_joints]
                sc = score_joint_path(start_joints, cand)
                if sc < best_sc:
                    best_sc = sc
                    best_cand = cand
    return best_sc, best_cand


def refine_1wp_coordinate_descent(
    client: AtlasClient,
    start_joints: list,
    init_wp: list,
    init_path: list,
    init_score: float,
    goal_pos: list,
    goal_yaw: float,
    workspace: dict,
) -> list:
    """Refine a 1-waypoint Cartesian detour via deterministic coordinate descent (0 simTime cost)."""
    x_min = workspace.get("xMin", -0.75) + 0.08
    x_max = workspace.get("xMax", 0.85) - 0.08
    y_min = workspace.get("yMin", -0.80) + 0.08
    y_max = workspace.get("yMax", 0.80) - 0.08
    z_max = min(workspace.get("zMax", 1.15) - 0.08, 1.02)

    best_wp = list(init_wp)
    best_path = init_path
    best_score = init_score

    for step in (0.06, 0.025):
        for _ in range(2):
            improved = False
            for axis in range(3):
                for sign in (-1.0, 1.0):
                    cand_wp = list(best_wp)
                    cand_wp[axis] += sign * step
                    cand_wp[0] = max(x_min, min(x_max, cand_wp[0]))
                    cand_wp[1] = max(y_min, min(y_max, cand_wp[1]))
                    cand_wp[2] = max(0.08, min(z_max, cand_wp[2]))
                    if cand_wp == best_wp:
                        continue
                    sc, cand_path = eval_1wp_candidate(
                        client, start_joints, cand_wp, goal_pos, goal_yaw
                    )
                    if cand_path is not None and sc < best_score - 1e-3:
                        best_score = sc
                        best_wp = cand_wp
                        best_path = cand_path
                        improved = True
            if not improved:
                break
    return best_path


def plan_collision_free_path(
    client: AtlasClient,
    start_joints: list,
    goal_pos: list,
    goal_yaw: float = 0.0,
    start_pos: list = None,
    env: dict = None,
) -> list:
    """
    Plan a minimum-cost collision-free joint-space path from start_joints to goal_pos:
    1. Direct segment across all IK branches.
    2. Evaluate 1-waypoint detours and coordinate-refine the best waypoint.
    3. Evaluate 2-waypoint detours if no 1-waypoint detour succeeds.
    4. Deterministic 3D RRT fallback with shortcutting.
    """
    goal_solutions = [
        q
        for q in solve_pose_ik_all(client, goal_pos, goal_yaw, seed_joints=start_joints)
        if is_pose_clear(client, q)
    ]
    if not goal_solutions:
        raise RuntimeError(f"No collision-free IK solution for goal position {goal_pos}")

    # 1. Direct path
    best_direct = None
    best_direct_score = float("inf")
    for goal_joints in goal_solutions:
        if is_segment_clear(client, start_joints, goal_joints):
            sc = score_joint_path(start_joints, [goal_joints])
            if sc < best_direct_score:
                best_direct_score = sc
                best_direct = [goal_joints]
    if best_direct is not None:
        return best_direct

    if start_pos is None:
        fk = client.compute_fk(start_joints)
        start_pos = fk["data"]["tcp"]["position"] if fk.get("ok") else [0.38, 0.0, 0.60]

    obstacles = (env or {}).get("obstacles", [])
    workspace = (env or {}).get("workspace", {})
    candidates_1wp, candidates_2wp = build_candidate_waypoints(
        start_pos, goal_pos, obstacles, workspace
    )

    # 2. Evaluate all 1-waypoint candidates and refine the winner
    best_1wp = None
    best_1wp_wp = None
    best_1wp_score = float("inf")
    for wp in candidates_1wp:
        sc, cand = eval_1wp_candidate(client, start_joints, wp, goal_pos, goal_yaw)
        if cand is not None and sc < best_1wp_score:
            best_1wp_score = sc
            best_1wp_wp = wp
            best_1wp = cand
    if best_1wp is not None:
        return refine_1wp_coordinate_descent(
            client,
            start_joints,
            best_1wp_wp,
            best_1wp,
            best_1wp_score,
            goal_pos,
            goal_yaw,
            workspace,
        )

    # 3. Evaluate 2-waypoint candidates
    best_2wp = None
    best_2wp_score = float("inf")
    for wp1, wp2 in candidates_2wp:
        for j1 in solve_pose_ik_all(client, wp1, goal_yaw, seed_joints=start_joints):
            if not is_pose_clear(client, j1) or not is_segment_clear(client, start_joints, j1):
                continue
            for j2 in solve_pose_ik_all(client, wp2, goal_yaw, seed_joints=j1):
                if is_pose_clear(client, j2) and is_segment_clear(client, j1, j2):
                    for goal_joints in solve_pose_ik_all(client, goal_pos, goal_yaw, seed_joints=j2):
                        if is_pose_clear(client, goal_joints) and is_segment_clear(
                            client, j2, goal_joints
                        ):
                            cand = shortcut_joint_path(client, start_joints, [j1, j2, goal_joints])
                            sc = score_joint_path(start_joints, cand)
                            if sc < best_2wp_score:
                                best_2wp_score = sc
                                best_2wp = cand
    if best_2wp is not None:
        return best_2wp

    # 4. Deterministic 3D RRT fallback
    rng = random.Random(42)
    nodes = [(start_joints, -1)]
    primary_goal = goal_solutions[0]

    for _ in range(250):
        if rng.random() < 0.2:
            sample_pos = goal_pos
            target_q = primary_goal
        else:
            sample_pos = [
                rng.uniform(0.14, 0.75),
                rng.uniform(-0.62, 0.62),
                rng.uniform(0.16, 0.92),
            ]
            cand = solve_pose_ik(client, sample_pos, goal_yaw, seed_joints=start_joints)
            if cand is None:
                continue
            target_q = cand

        nearest_idx = min(range(len(nodes)), key=lambda i: joint_dist_sq(nodes[i][0], target_q))
        parent_joints = nodes[nearest_idx][0]

        for new_joints in solve_pose_ik_all(
            client, sample_pos, goal_yaw, seed_joints=parent_joints
        ):
            if not is_pose_clear(client, new_joints):
                continue
            if not is_segment_clear(client, parent_joints, new_joints):
                continue
            new_idx = len(nodes)
            nodes.append((new_joints, nearest_idx))

            for goal_joints in solve_pose_ik_all(
                client, goal_pos, goal_yaw, seed_joints=new_joints
            ):
                if is_pose_clear(client, goal_joints) and is_segment_clear(
                    client, new_joints, goal_joints
                ):
                    path = [goal_joints]
                    curr = new_idx
                    while curr != -1:
                        path.append(nodes[curr][0])
                        curr = nodes[curr][1]
                    path.reverse()
                    return shortcut_joint_path(client, start_joints, path[1:])
            break

    raise RuntimeError(f"Could not find collision-free path to {goal_pos}")


def execute_path(client: AtlasClient, path: list, speed_scale: float = 1.0) -> list:
    last_joints = None
    for joints in path:
        res = client.move_joints(joints, {"speedScale": speed_scale})
        if not res.get("ok"):
            raise RuntimeError(f"move_joints failed: {res.get('message')}")
        last_joints = res["data"]["joints"]
    return last_joints


def publish_planned_tcp_path(client: AtlasClient, start_pos: list, joint_path: list) -> None:
    waypoints = [start_pos]
    for joints in joint_path:
        fk = client.compute_fk(joints)
        if fk.get("ok"):
            waypoints.append(fk["data"]["tcp"]["position"])
    if len(waypoints) >= 2:
        client.set_planned_path(waypoints)


def run_mission(client: AtlasClient) -> None:
    env = client.scan_environment()["data"]
    state = client.get_robot_state()["data"]
    current_joints = state["joints"]
    current_pos = state["endEffectorPose"]["position"]

    dest = env["destination"]
    target_id = dest.get("targetObjectId", "EM-01")
    obj = get_target_object(env, target_id)
    obj_pos = obj["position"]
    obj_yaw = obj.get("yaw", 0.0)
    dest_pos = dest["position"]
    dest_yaw = dest.get("yaw", obj_yaw) if dest.get("yawTolerance") is not None else obj_yaw

    if state.get("gripper", {}).get("state") != "open":
        client.open_gripper()

    # 1. Plan directly to grasp_pos (uses 1 move if clear, or 1-wp/2-wp clearance detour)
    grasp_pos = [obj_pos[0], obj_pos[1], obj_pos[2]]
    approach_path = plan_collision_free_path(
        client, current_joints, grasp_pos, obj_yaw, start_pos=current_pos, env=env
    )
    publish_planned_tcp_path(client, current_pos, approach_path)
    current_joints = execute_path(client, approach_path, speed_scale=1.0)

    # 2. Grasp & recover cleanly from GRIPPER_SLIP_FAULT
    for _ in range(4):
        grip_res = client.close_gripper()
        insp = client.inspect_gripper()["data"]
        if grip_res.get("ok") and insp.get("holdingObjectId"):
            break

        client.open_gripper()
        if grip_res.get("code") != "GRIPPER_SLIP_FAULT":
            pose_res = client.get_object_pose(obj["id"])
            if pose_res.get("ok"):
                obj_pos = pose_res["data"]["position"]
                obj_yaw = pose_res["data"].get("yaw", obj_yaw)
            realign = plan_collision_free_path(
                client, current_joints, [obj_pos[0], obj_pos[1], obj_pos[2]], obj_yaw, env=env
            )
            current_joints = execute_path(client, realign, speed_scale=1.0)
    else:
        raise RuntimeError(f"Failed to grasp {obj['id']} after retries.")

    # 3. Compute exact held-object offset right after grasp to eliminate sensor noise at release
    held_res = client.get_object_pose(obj["id"])
    tcp_now = client.get_end_effector_pose()["data"]["position"]
    if held_res.get("ok") and held_res["data"].get("held"):
        true_obj_pos = held_res["data"]["position"]
        ox = true_obj_pos[0] - tcp_now[0]
        oy = true_obj_pos[1] - tcp_now[1]
        oz = true_obj_pos[2] - tcp_now[2]
        dyaw = dest_yaw - obj_yaw
        if abs(dyaw) > 1e-6:
            c = math.cos(dyaw)
            s = math.sin(dyaw)
            ox, oy = ox * c - oy * s, ox * s + oy * c
        offset = [ox, oy, oz]
    else:
        offset = [0.0, 0.0, 0.0]

    # Target held object center 2 mm above resting destination center (safe dropHeight ~2 mm)
    place_pos = [
        dest_pos[0] - offset[0],
        dest_pos[1] - offset[1],
        dest_pos[2] + 0.002 - offset[2],
    ]

    # 4. Plan collision-free transfer directly from grasp pose to release pose
    transfer_path = plan_collision_free_path(
        client, current_joints, place_pos, dest_yaw, start_pos=tcp_now, env=env
    )
    publish_planned_tcp_path(client, tcp_now, transfer_path)
    execute_path(client, transfer_path, speed_scale=1.0)

    # 5. Release cleanly on Station B
    release_res = client.open_gripper()
    if not release_res.get("ok"):
        raise RuntimeError(f"Release failed: {release_res.get('message')}")

    status = client.get_mission_status()["data"]
    print(f"[python-controller] Mission status: success={status['success']}, reason={status['reason']}")


if __name__ == "__main__":
    with AtlasClient() as atlas:
        run_mission(atlas)
