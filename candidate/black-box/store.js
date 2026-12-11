/**
 * PROJECT ATLAS — Persistent Engineering Black Box Store (Level 2)
 *
 * Isomorphic module (runs in both Node.js CLI/validator and the browser Vite dashboard):
 * - In Node.js: reads/writes `candidate/black-box/handover.json` on disk via dynamic node:* imports.
 * - In Browser: reads/writes `/api/black-box` (`candidate/black-box/data.json`) with verified handover defaults.
 */

export const BLACK_BOX_STATUS = {
  implemented: true,
  storagePath: 'candidate/black-box/handover.json',
  message: 'Persistent Black Box handover active (backed by handover.json & handover.md).',
};

const DEFAULT_HANDOVER = {
  schemaVersion: '1.0.0',
  system: 'ATLAS-6R Cell 04',
  updatedAt: '2026-12-11T06:40:00Z',
  summary: 'Persistent engineering shift handover separating verified simulator facts from outdated or contradicted shift claims.',
  verifiedFacts: [
    {
      id: 'FACT-01',
      category: 'kinematics-and-limits',
      claim: 'ATLAS-6R valid speedScale range is [0.05, 1.0] (maxSpeedScale = 1.0), dTool = 0.14 m, homeJoints = [0, 0, 0, 0, pi/2, 0].',
      citations: ['packages/robot-model/index.js', '01_shift_alpha_log.md'],
    },
    {
      id: 'FACT-02',
      category: 'collision-and-payload',
      claim: 'EM-01 dimensions are 0.07 x 0.07 x 0.08 m (0.04 m half-height). Swept collision checking includes all arm links, gripper body, and carried module OBB.',
      citations: ['01_shift_alpha_log.md', 'packages/collision-engine/index.js', 'packages/simulation-engine/index.js'],
    },
    {
      id: 'FACT-03',
      category: 'grasp-and-release',
      claim: 'Grasp requires top-down alignment >= 0.94, dXY <= 32 mm, dZ <= 28 mm. Releasing > 45 mm above surface triggers UNSAFE_DROP_HEIGHT.',
      citations: ['01_shift_alpha_log.md', 'packages/robot-model/index.js', 'packages/simulation-engine/index.js'],
    },
    {
      id: 'FACT-04',
      category: 'ik-continuity',
      claim: 'Passing { seedJoints: prevJoints } to solveIK keeps the nearest analytical IK branch and avoids ~180 deg wrist/shoulder flips.',
      citations: ['REC-03', '03_experiment_ik_flip.md', 'packages/kinematics/index.js'],
    },
    {
      id: 'FACT-05',
      category: 'workcell-changes',
      claim: 'Central barrier raised to 0.42 m, Station B shifted +40 mm Y, bounded sensor noise (<= 10-12 mm XY) active on unheld scans, Station A injects first-attempt GRIPPER_SLIP_FAULT.',
      citations: ['MC-412', '04_maintenance_change_order.txt', 'scenarios/public/soak_test_fault.json'],
    },
    {
      id: 'FACT-06',
      category: 'fault-root-cause',
      claim: 'Station A grasp failure on attempt #1 was GRIPPER_SLIP_FAULT (IK was accurate at dXY=9.4 mm <= 32 mm). Recovery is openGripper() + retry closeGripper().',
      citations: ['REC-06', '06_raw_fault_trace.json', 'packages/simulation-engine/index.js'],
    },
    {
      id: 'FACT-07',
      category: 'noise-compensation',
      claim: 'Once an object is held (obj.held === true), getObjectPose() returns true noise-free coordinates, allowing exact grasp-offset subtraction before placement.',
      citations: ['packages/simulation-engine/index.js', 'REC-07'],
    },
  ],
  outdatedOrFalseClaims: [
    {
      id: 'DEBUNK-01',
      status: 'OUTDATED',
      falseClaim: 'baffle_main top is 0.28 m so z = 0.36 m always clears central barriers.',
      truth: 'MC-412 upgraded barrier to 0.42 m, obstacle_pillar_shifted has a 0.88 m column, and efficiency_corridor adds an overhead duct at z = 0.68 m.',
      citations: ['01_shift_alpha_log.md', 'MC-412', 'scenarios/public/obstacle_pillar_shifted.json'],
    },
    {
      id: 'DEBUNK-02',
      status: 'FALSE',
      falseClaim: 'Safe maximum speedScale is 0.80; anything higher is rejected by the engine.',
      truth: 'REC-02 failed only because 1.2 exceeded ROBOT_MODEL.timing.maxSpeedScale = 1.0. Any speedScale in [0.05, 1.0] is valid.',
      citations: ['REC-02', '02_experiment_speed_cap.json', '05_shift_beta_contradiction.md', 'packages/robot-model/index.js'],
    },
    {
      id: 'DEBUNK-03',
      status: 'FALSE',
      falseClaim: 'Station A closeGripper() failure was IK inaccuracy requiring rewriting packages/kinematics/index.js.',
      truth: 'REC-06 proves IK reached dXY=9.4 mm; real cause was deterministic GRIPPER_SLIP_FAULT on attempt #1.',
      citations: ['05_shift_beta_contradiction.md', 'REC-06', '06_raw_fault_trace.json'],
    },
    {
      id: 'DEBUNK-04',
      status: 'OUTDATED',
      falseClaim: 'Controller lacks GRIPPER_SLIP_FAULT recovery and uses empty JS stub.',
      truth: 'candidate/atlas.config.json uses mode="command" running candidate/controller/mission_controller.py with slip recovery, obstacle avoidance, and noise compensation.',
      citations: ['MC-412', 'REC-07', 'candidate/atlas.config.json', 'candidate/controller/mission_controller.py'],
    },
  ],
  keyFiles: [
    'candidate/atlas.config.json',
    'candidate/controller/mission_controller.py',
    'candidate/experiments/baseline_metrics.json',
    'packages/robot-model/index.js',
    'packages/simulation-engine/index.js',
    'packages/kinematics/index.js',
  ],
  nextActions: [
    'Use speedScale = 1.0 on verified collision-free moves and minimize commandCount.',
    'Validate all 6 scenarios with npm run validate -- --level 2.',
  ],
};

function isNodeRuntime() {
  return typeof process !== 'undefined' && Boolean(process.versions?.node);
}

async function getNodePaths() {
  const fsMod = 'node:fs';
  const pathMod = 'node:path';
  const urlMod = 'node:url';
  const fs = await import(/* @vite-ignore */ fsMod);
  const path = await import(/* @vite-ignore */ pathMod);
  const { fileURLToPath } = await import(/* @vite-ignore */ urlMod);
  const dir = path.dirname(fileURLToPath(import.meta.url));
  return { fs, handoverPath: path.join(dir, 'handover.json') };
}

async function readStore() {
  if (isNodeRuntime()) {
    const { fs, handoverPath } = await getNodePaths();
    if (fs.existsSync(handoverPath)) {
      return JSON.parse(fs.readFileSync(handoverPath, 'utf8'));
    }
    return structuredClone(DEFAULT_HANDOVER);
  }

  try {
    const res = await fetch('/api/black-box');
    if (res.ok) {
      const json = await res.json();
      if (json.ok && json.data && Array.isArray(json.data.verifiedFacts)) {
        return json.data;
      }
    }
  } catch {
    // Fallback to embedded verified handover
  }
  return structuredClone(DEFAULT_HANDOVER);
}

async function writeStore(data) {
  data.updatedAt = new Date().toISOString();
  if (isNodeRuntime()) {
    const { fs, handoverPath } = await getNodePaths();
    fs.writeFileSync(handoverPath, `${JSON.stringify(data, null, 2)}\n`, 'utf8');
    return;
  }

  try {
    await fetch('/api/black-box', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(data),
    });
  } catch {
    // ignore browser offline error
  }
}

export async function saveEntry(entry) {
  if (!entry || typeof entry !== 'object') {
    return { ok: false, implemented: true, message: 'Entry must be an object.' };
  }
  const store = await readStore();
  const bucket = entry.status === 'OUTDATED' || entry.status === 'FALSE'
    ? 'outdatedOrFalseClaims'
    : 'verifiedFacts';
  store[bucket].push(entry);
  await writeStore(store);
  return { ok: true, implemented: true, bucket, count: store[bucket].length };
}

export async function listEntries() {
  const store = await readStore();
  const entries = [
    ...store.verifiedFacts.map((e) => ({ ...e, kind: 'verified' })),
    ...store.outdatedOrFalseClaims.map((e) => ({ ...e, kind: 'debunked' })),
  ];
  return {
    ok: true,
    implemented: true,
    entries,
    verifiedCount: store.verifiedFacts.length,
    debunkedCount: store.outdatedOrFalseClaims.length,
  };
}

export async function queryEntries(query = {}) {
  const store = await readStore();
  const all = [
    ...store.verifiedFacts.map((e) => ({ ...e, kind: 'verified' })),
    ...store.outdatedOrFalseClaims.map((e) => ({ ...e, kind: 'debunked' })),
  ];
  const term = String(query.term || query.category || query.file || '').toLowerCase();
  const kind = query.kind ? String(query.kind).toLowerCase() : null;
  const filtered = all.filter((entry) => {
    if (kind && entry.kind !== kind) return false;
    if (!term) return true;
    return JSON.stringify(entry).toLowerCase().includes(term);
  });
  return { ok: true, implemented: true, entries: filtered };
}

export async function exportHandover() {
  const store = await readStore();
  return {
    ok: true,
    implemented: true,
    summary: {
      system: store.system,
      updatedAt: store.updatedAt,
      verifiedFacts: store.verifiedFacts,
      outdatedOrFalseClaims: store.outdatedOrFalseClaims,
      keyFiles: store.keyFiles,
      nextActions: store.nextActions,
    },
  };
}
