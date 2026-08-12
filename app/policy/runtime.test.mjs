import assert from 'node:assert/strict';
import fs from 'node:fs';

import { CrowdNavPolicyRuntime } from './runtime.js';
import { PolicyWeights } from './weights.js';

const manifest = JSON.parse(
    fs.readFileSync('./app/assets/models/crowdnav/policy.manifest.json', 'utf8')
);
const binary = fs.readFileSync('./app/assets/models/crowdnav/policy.f32.bin');
const weights = new PolicyWeights(manifest, binary);
const runtime = new CrowdNavPolicyRuntime(weights, { graphObstacleBudget: 20 });

assert.equal(weights.names.length, 52);
assert.equal(weights.getTensor('actor.fc1.weight').shape.join('x'), '256x16');
assert.equal(manifest.config.robotType, 'unicycle');
assert.equal(manifest.config.trainingGoalTolerance, 0.6);
assert.equal(manifest.config.trainingGoalMinDistance, 6.0);

const robot = {
    x: 1,
    y: 7.5,
    vx: 0,
    vy: 0,
    theta: 0
};
const goal = { x: 20, y: 7.5 };
const obstacles = Array.from({ length: 50 }, (_, index) => ({
    id: `obstacle-${index}`,
    x: 2.4 + (index % 10) * 1.85,
    y: 1.2 + Math.floor(index / 10) * 2.75,
    vx: 0.25 * Math.cos(index),
    vy: 0.25 * Math.sin(index),
    radius: 0.5
}));

const first = runtime.infer({
    frameKey: '0:0',
    robot,
    robotRadius: 0.3,
    goal,
    obstacles,
    graphObstacleBudget: 20
});

assert.equal(first.graph.obstacleIds.length, 20);
assert.equal(first.graph.omittedObstacleIds.length, 30);
assert.equal(first.graph.currentNodes.length, 22);
assert.equal(first.graph.currentEdges.length, 231);
assert.equal(first.graph.currentDirectedEdgeCount, 462);
assert.equal(first.graph.temporalNodeCount, 66);
assert.equal(first.graph.temporalDirectedEdgeCount, 1474);
assert.equal(first.qp.selectedObstacleIds.length, 3);
assert.ok(first.nominalBodyVelocity.every(Number.isFinite));
assert.ok(first.nominalWorldVelocity.every(Number.isFinite));
assert.ok(first.rawPolicyControl.every(Number.isFinite));
assert.ok(first.executedAction.every(Number.isFinite));
assert.equal(Object.keys(first.betaById).length, 20);
assert.equal(Object.keys(first.rSafeById).length, 20);
assert.deepEqual(first.betaRange, { min: 0.05, max: 0.4 });
assert.ok(Object.values(first.betaById).every((beta) => (
    beta >= first.betaRange.min && beta <= first.betaRange.max
)));
const selectedBetaTotal = first.qp.selectedObstacles.reduce(
    (sum, obstacle) => sum + obstacle.beta,
    0
);
assert.ok(Math.abs(selectedBetaTotal - 0.5) < 1e-6);

const cached = runtime.infer({
    frameKey: '0:0',
    robot: { ...robot, x: 99 },
    robotRadius: 0.3,
    goal,
    obstacles,
    graphObstacleBudget: 20
});
assert.equal(cached, first);

const changedObstacles = obstacles
    .filter((obstacle) => obstacle.id !== 'obstacle-0')
    .map((obstacle) => ({ ...obstacle, x: obstacle.x + obstacle.vx * 0.1 }));
changedObstacles.push({
    id: 'new-obstacle',
    x: robot.x + 0.9,
    y: robot.y + 0.8,
    vx: -0.1,
    vy: 0,
    radius: 0.45
});

const second = runtime.infer({
    frameKey: '0:1',
    robot: { ...robot, x: 1.05, vx: 0.5 },
    robotRadius: 0.3,
    goal,
    obstacles: changedObstacles,
    graphObstacleBudget: 20
});
assert.notEqual(second, first);
assert.ok(second.graph.obstacleIds.includes('new-obstacle'));
assert.ok(second.qp.selectedObstacleIds.includes('new-obstacle'));
assert.ok(second.inferenceMs >= 0);

runtime.reset();
const sparse = runtime.infer({
    frameKey: '1:0',
    robot,
    robotRadius: 0.3,
    goal,
    obstacles: obstacles.slice(0, 2),
    graphObstacleBudget: 20
});
assert.equal(sparse.qp.selectedObstacleIds.length, 2);
assert.deepEqual(sparse.betaRange, { min: 0.05, max: 0.45 });
assert.ok(Math.abs(sparse.qp.selectedObstacles.reduce(
    (sum, obstacle) => sum + obstacle.beta,
    0
) - 0.5) < 1e-6);

const siManifest = JSON.parse(
    fs.readFileSync(
        './app/assets/models/crowdnav/single_integrator/policy.manifest.json',
        'utf8'
    )
);
const siBinary = fs.readFileSync(
    './app/assets/models/crowdnav/single_integrator/policy.f32.bin'
);
const siWeights = new PolicyWeights(siManifest, siBinary);
const siRuntime = new CrowdNavPolicyRuntime(siWeights, { graphObstacleBudget: 20 });
const siResult = siRuntime.infer({
    frameKey: 'si:0',
    robot: { ...robot, theta: 1.2 },
    robotRadius: 0.3,
    goal,
    obstacles,
    graphObstacleBudget: 20
});

assert.equal(siManifest.config.robotType, 'single_integrator');
assert.equal(siManifest.config.trainingGoalTolerance, 0.3);
assert.equal(siManifest.config.trainingGoalMinDistance, 8.0);
assert.deepEqual(siManifest.config.actionLow, [-1.5, -1.5]);
assert.deepEqual(siManifest.config.actionHigh, [1.5, 1.5]);
assert.equal(siRuntime.robotType, 'single_integrator');
assert.equal(siResult.robotType, 'single_integrator');
assert.equal(siResult.qp.selectedObstacleIds.length, 3);
assert.ok(siResult.rawPolicyControl.every(Number.isFinite));
assert.ok(siResult.executedAction.every((value) => Number.isFinite(value) && Math.abs(value) <= 1.5));
assert.notEqual(siRuntime.history, runtime.history);
assert.equal(runtime.lastFrameKey, '1:0');
assert.equal(siRuntime.lastFrameKey, 'si:0');

console.log(
    `✓ loaded both 52-tensor policies; dynamic 20/50 graphs and nearest-3 QPs are finite`
);
console.log(
    `  first inference ${first.inferenceMs.toFixed(1)} ms; second ${second.inferenceMs.toFixed(1)} ms`
);
