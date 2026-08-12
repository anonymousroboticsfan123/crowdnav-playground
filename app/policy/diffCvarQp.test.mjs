import assert from 'node:assert/strict';

import {
    cvarCoefficient,
    normalQuantile,
    policyActionToEnvironmentAction,
    selectNearestQpObstacles,
    solveDiffCvarSingleIntegrator,
    solveDiffCvarUnicycle
} from './diffCvarQp.js';

const checks = [];

function check(name, test) {
    checks.push({ name, test });
}

function nearlyEqual(actual, expected, tolerance = 1e-8) {
    assert.ok(
        Math.abs(actual - expected) <= tolerance,
        `expected ${actual} to be within ${tolerance} of ${expected}`
    );
}

check('inverse normal and CVaR coefficient match standard values', () => {
    nearlyEqual(normalQuantile(0.5), 0, 1e-12);
    nearlyEqual(normalQuantile(0.95), 1.6448536269514722, 1e-8);
    nearlyEqual(cvarCoefficient(0.5), Math.sqrt(2 / Math.PI), 1e-12);
});

check('post-QP action transform applies tanh, scale, and bias', () => {
    const transformed = policyActionToEnvironmentAction([1, -0.5], [-1.5, -1.57], [1.5, 1.57]);
    nearlyEqual(transformed.squashed[0], Math.tanh(1));
    nearlyEqual(transformed.squashed[1], Math.tanh(-0.5));
    nearlyEqual(transformed.action[0], 1.5 * Math.tanh(1));
    nearlyEqual(transformed.action[1], 1.57 * Math.tanh(-0.5));
});

check('nearest-QP selection uses active center distance and stable ties', () => {
    const robot = { x: 0, y: 0 };
    const obstacles = [
        { id: 'far', x: 4, y: 0 },
        { id: 'tie-a', x: 1, y: 0 },
        { id: 'inactive', x: 0.1, y: 0, active: false },
        { id: 'tie-b', x: 0, y: 1 }
    ];
    assert.deepEqual(
        selectNearestQpObstacles(robot, obstacles, 3).map(({ obstacle }) => obstacle.id),
        ['tie-a', 'tie-b', 'far']
    );
});

check('empty scene pads five inactive rows and follows the nominal lookahead velocity', () => {
    const result = solveDiffCvarUnicycle({
        robot: { x: 0, y: 0, theta: 0 },
        nominalWorldVelocity: [1, 0],
        obstacles: []
    });
    assert.deepEqual(result.selectedObstacleIds, []);
    assert.equal(result.qpSlots.length, 5);
    assert.ok(result.qpSlots.every((slot) => !slot.active));
    nearlyEqual(result.rawPolicyControl[0], 2 / (2 + 1e-6), 1e-7);
    nearlyEqual(result.rawPolicyControl[1], 0, 1e-8);
    assert.ok(result.slacks.every((slack) => slack <= 1e-7));
    assert.ok(result.diagnostics.maximumConstraintViolation <= 1e-7);
});

check('single-integrator empty scene follows the direct velocity objective', () => {
    const result = solveDiffCvarSingleIntegrator({
        robot: { x: 0, y: 0 },
        nominalWorldVelocity: [0.8, -0.35],
        obstacles: [],
        config: {
            actionLow: [-1.5, -1.5],
            actionHigh: [1.5, 1.5]
        }
    });
    nearlyEqual(result.rawPolicyControl[0], 0.8);
    nearlyEqual(result.rawPolicyControl[1], -0.35);
    nearlyEqual(result.diagnostics.lookaheadVelocity[0], 0.8);
    nearlyEqual(result.diagnostics.lookaheadVelocity[1], -0.35);
    assert.ok(result.slacks.every((slack) => slack <= 1e-8));
});

check('fewer than five obstacles are padded while learned values stay aligned', () => {
    const obstacles = [
        { id: 'second', x: 2, y: 0, vx: 0, vy: 0, radius: 0.4 },
        { id: 'first', x: 1, y: 0, vx: 0, vy: 0, radius: 0.4 }
    ];
    const result = solveDiffCvarUnicycle({
        robot: { x: 0, y: 0, theta: 0 },
        nominalWorldVelocity: [0.8, 0],
        obstacles,
        beta: [0.2, 0.1],
        rSafe: [0.8, 0.7]
    });
    assert.deepEqual(result.selectedObstacleIds, ['first', 'second']);
    assert.equal(result.qpSlots.length, 5);
    assert.equal(result.qpSlots[0].beta, 0.1);
    assert.equal(result.qpSlots[1].beta, 0.2);
    assert.ok(result.qpSlots.slice(2).every((slot) => !slot.active));
    assert.ok(result.rawPolicyControl.every(Number.isFinite));
    assert.ok(result.slacks.every((slack) => slack >= 0));
});

check('a close obstacle ahead changes forward motion and returns a feasible slack QP', () => {
    const result = solveDiffCvarUnicycle({
        robot: { x: 0, y: 0, theta: 0 },
        nominalWorldVelocity: [1.2, 0],
        obstacles: [{
            id: 'ahead',
            x: 0.85,
            y: 0,
            vx: 0,
            vy: 0,
            radius: 0.4,
            beta: 0.2,
            rSafe: 0.75
        }]
    });
    assert.ok(result.rawPolicyControl[0] < result.nominalUnicycleControl[0]);
    assert.ok(result.rawPolicyControl[0] >= -1.5 - 1e-7);
    assert.ok(result.rawPolicyControl[0] <= 1.5 + 1e-7);
    assert.ok(result.rawPolicyControl[1] >= -1.57 - 1e-7);
    assert.ok(result.rawPolicyControl[1] <= 1.57 + 1e-7);
    assert.ok(result.diagnostics.maximumConstraintViolation <= 1e-6);
    assert.ok(result.diagnostics.feasible);
});

check('single-integrator CBF changes direct velocity and respects symmetric bounds', () => {
    const result = solveDiffCvarSingleIntegrator({
        robot: { x: 0, y: 0 },
        nominalWorldVelocity: [1.2, 0.15],
        obstacles: [{
            id: 'ahead',
            x: 0.85,
            y: 0,
            vx: 0,
            vy: 0,
            radius: 0.4,
            beta: 0.2,
            rSafe: 0.75
        }],
        config: {
            actionLow: [-1.5, -1.5],
            actionHigh: [1.5, 1.5]
        }
    });
    assert.ok(result.rawPolicyControl[0] < result.nominalPolicyControl[0]);
    assert.ok(result.rawPolicyControl.every((value) => (
        Number.isFinite(value) && value >= -1.5 - 1e-7 && value <= 1.5 + 1e-7
    )));
    assert.ok(result.diagnostics.maximumConstraintViolation <= 1e-6);
    assert.ok(result.diagnostics.feasible);
});

check('crowded moving scene stays finite, bounded, and QP-feasible', () => {
    const obstacles = Array.from({ length: 12 }, (_, index) => {
        const angle = index * 2 * Math.PI / 12;
        const radius = 0.9 + 0.08 * (index % 4);
        return {
            id: `human-${index}`,
            x: radius * Math.cos(angle),
            y: radius * Math.sin(angle),
            vx: -0.2 * Math.sin(angle),
            vy: 0.2 * Math.cos(angle),
            radius: 0.4,
            beta: 0.05 + 0.03 * (index % 5),
            rSafe: 0.75 + 0.05 * (index % 3)
        };
    });
    const result = solveDiffCvarUnicycle({
        robot: { x: 0, y: 0, theta: 0.4 },
        nominalWorldVelocity: [1.1, -0.25],
        obstacles
    });
    assert.equal(result.selectedObstacleIds.length, 5);
    assert.ok(result.rawPolicyControl.every(Number.isFinite));
    assert.ok(result.executedAction.every(Number.isFinite));
    assert.ok(result.slacks.every((slack) => Number.isFinite(slack) && slack >= 0));
    assert.ok(result.rawPolicyControl[0] >= -1.5 - 1e-6);
    assert.ok(result.rawPolicyControl[0] <= 1.5 + 1e-6);
    assert.ok(result.rawPolicyControl[1] >= -1.57 - 1e-6);
    assert.ok(result.rawPolicyControl[1] <= 1.57 + 1e-6);
    assert.ok(result.diagnostics.maximumConstraintViolation <= 1e-6);
});

let failures = 0;
for (const { name, test } of checks) {
    try {
        test();
        console.log(`✓ ${name}`);
    } catch (error) {
        failures += 1;
        console.error(`✗ ${name}`);
        console.error(error);
    }
}

if (failures > 0) {
    process.exitCode = 1;
} else {
    console.log(`\n${checks.length} Diff-CVaR QP checks passed.`);
}
