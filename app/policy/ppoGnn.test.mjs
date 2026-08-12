import assert from 'node:assert/strict';
import fs from 'node:fs';
import test from 'node:test';

import { PpoGnnActorPolicy } from './gnnActor.js';
import { PpoGnnPolicyRuntime } from './runtime.js';
import { PolicyWeights } from './weights.js';

function scene(obstacleCount) {
    return {
        robot: { x: 1, y: 2, vx: 0.2, vy: -0.1, theta: 0.25, radius: 0.3 },
        goal: { x: 8, y: 5 },
        obstacles: Array.from({ length: obstacleCount }, (_, index) => ({
            id: `obstacle-${index}`,
            x: 1 + (obstacleCount - index) * 0.2,
            y: 2 + index * 0.01,
            vx: 0.1,
            vy: -0.05,
            radius: 0.4,
            active: true
        }))
    };
}

function loadProfile(robotType) {
    const base = `./app/assets/models/crowdnav/ppo_gnn/${robotType}`;
    const manifest = JSON.parse(fs.readFileSync(`${base}/policy.manifest.json`, 'utf8'));
    const binary = fs.readFileSync(`${base}/policy.f32.bin`);
    return { manifest, weights: new PolicyWeights(manifest, binary) };
}

test('PPO-GNN graph uses nearest 20 obstacles and a three-frame history', () => {
    const { weights } = loadProfile('unicycle');
    const actor = new PpoGnnActorPolicy(weights);
    const current = scene(25);
    const graph = actor.createGraph([current]);

    assert.equal(graph.historyLength, 3);
    assert.equal(graph.selectedObstacleIds.length, 20);
    assert.equal(graph.omittedObstacleIds.length, 5);
    assert.equal(graph.entityCount, 22);
    assert.equal(graph.nodeCount, 66);
    assert.deepEqual(
        graph.selectedObstacleIds,
        [...current.obstacles]
            .sort((left, right) => {
                const leftDistance = Math.hypot(left.x - current.robot.x, left.y - current.robot.y);
                const rightDistance = Math.hypot(right.x - current.robot.x, right.y - current.robot.y);
                return leftDistance - rightDistance || left.id.localeCompare(right.id);
            })
            .slice(0, 20)
            .map((obstacle) => obstacle.id)
    );
});

test('PPO-GNN graph keeps smaller scenes dynamic without inactive policy outputs', () => {
    const { weights } = loadProfile('single_integrator');
    const actor = new PpoGnnActorPolicy(weights);
    const graph = actor.createGraph([scene(2)]);

    assert.equal(graph.selectedObstacleIds.length, 2);
    assert.equal(graph.omittedObstacleIds.length, 0);
    assert.equal(graph.entityCount, 4);
    assert.equal(graph.nodeCount, 12);
    assert.ok(Array.from(graph.nodeMask).every((value) => value === 1));
});

for (const robotType of ['unicycle', 'single_integrator']) {
    test(`${robotType} PPO-GNN runtime loads the evaluated checkpoint and returns bounded actions`, () => {
        const { manifest, weights } = loadProfile(robotType);
        const actor = new PpoGnnActorPolicy(weights);
        const runtime = new PpoGnnPolicyRuntime(weights, { graphObstacleBudget: 20 });
        const current = scene(25);
        const result = runtime.infer({
            frameKey: 'episode:0',
            robot: current.robot,
            robotRadius: current.robot.radius,
            goal: current.goal,
            obstacles: current.obstacles
        });

        assert.equal(weights.names.length, 44);
        assert.equal(manifest.config.modelType, 'ppo_gnn');
        assert.equal(manifest.config.robotType, robotType);
        assert.equal(
            manifest.source.checkpointStep,
            robotType === 'unicycle' ? 14745600 : 17612800
        );
        assert.equal(actor.config.historyLen, 3);
        assert.equal(actor.maxObstacles, 20);
        assert.equal(result.method, 'ppo_gnn');
        assert.equal(result.robotType, robotType);
        assert.equal(result.selectedObstacleIds.length, 20);
        assert.equal(result.omittedObstacleIds.length, 5);
        assert.equal(result.graph.obstacleIds.length, 20);
        result.executedAction.forEach((value, index) => {
            assert.ok(Number.isFinite(value));
            assert.ok(value >= manifest.config.actionLow[index] - 1e-6);
            assert.ok(value <= manifest.config.actionHigh[index] + 1e-6);
        });

        const cached = runtime.infer({
            frameKey: 'episode:0',
            robot: { ...current.robot, x: 99 },
            goal: current.goal,
            obstacles: current.obstacles
        });
        assert.equal(cached, result);
        runtime.reset();
        assert.equal(runtime.history.frames.length, 0);
        assert.equal(runtime.lastFrameKey, null);
    });
}
