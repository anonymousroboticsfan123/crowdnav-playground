import assert from 'node:assert/strict';

import {
    createScenarioConfig,
    PLAYGROUND_METHODS,
    ROBOT_MODELS
} from '../app/config.js';
import { PlaygroundSimulation } from '../app/simulation.js';

const EPSILON = 1e-9;

function nearlyEqual(actual, expected, epsilon = EPSILON) {
    assert.ok(
        Math.abs(actual - expected) <= epsilon,
        `expected ${actual} to be within ${epsilon} of ${expected}`
    );
}

function nearlyEqualVector(actual, expected, epsilon = EPSILON) {
    assert.equal(actual.length, expected.length);
    for (let index = 0; index < actual.length; index += 1) {
        nearlyEqual(actual[index], expected[index], epsilon);
    }
}

function makePoliciesUnavailable(simulation) {
    for (const method of Object.values(PLAYGROUND_METHODS)) {
        for (const robotModel of Object.values(ROBOT_MODELS)) {
            simulation.setPolicyController(method, robotModel, null);
        }
    }
}

function makeReadyDiffCvarPolicy(robotType, executedAction = [0.4, 0]) {
    return {
        method: 'diff_cvar_rl',
        robotType,
        reset() {},
        infer() {
            return {
                robotType,
                nominalBodyVelocity: [...executedAction],
                nominalWorldVelocity: [...executedAction],
                rawPolicyControl: [...executedAction],
                executedAction: [...executedAction],
                filteredWorldVelocity: [...executedAction],
                betaById: {},
                betaRange: { min: 0.05, max: 0.4 },
                rSafeById: {},
                inferenceMs: 0,
                graph: {
                    obstacleIds: [],
                    currentNodes: [],
                    currentDirectedEdgeCount: 0
                },
                qp: {
                    selectedObstacleIds: [],
                    selectedObstacles: [],
                    slacks: [],
                    diagnostics: {
                        status: 'solved',
                        feasible: true,
                        maximumConstraintViolation: 0
                    }
                }
            };
        }
    };
}

function createEmptySimulation() {
    const config = createScenarioConfig();
    config.obstacle.randomCount = 0;
    const simulation = new PlaygroundSimulation(config);
    makePoliciesUnavailable(simulation);
    simulation.setRobotModel(ROBOT_MODELS.SINGLE_INTEGRATOR);
    simulation.clearObstacles();
    simulation.setGoal({ x: 20, y: 7.5 });
    simulation.resetVehicle();
    return { config, simulation };
}

const checks = [];

function check(name, test) {
    checks.push({ name, test });
}

check('configuration exposes only the two requested ground dynamics', () => {
    const config = createScenarioConfig();
    assert.deepEqual(
        Object.values(ROBOT_MODELS).sort(),
        ['single_integrator', 'unicycle']
    );
    assert.equal(config.defaultRobotModel, ROBOT_MODELS.UNICYCLE);
    assert.deepEqual(
        Object.keys(config.robotModels).sort(),
        Object.values(ROBOT_MODELS).sort()
    );
    assert.deepEqual(
        Object.keys(config.nominal).sort(),
        Object.values(ROBOT_MODELS).sort()
    );
    assert.equal(config.robotModels[ROBOT_MODELS.SINGLE_INTEGRATOR].model, ROBOT_MODELS.SINGLE_INTEGRATOR);
    assert.equal(config.robotModels[ROBOT_MODELS.UNICYCLE].model, ROBOT_MODELS.UNICYCLE);
    assert.ok(config.robotModels[ROBOT_MODELS.SINGLE_INTEGRATOR].vMax > 0);
    assert.ok(config.robotModels[ROBOT_MODELS.UNICYCLE].vMax > 0);
    assert.ok(config.robotModels[ROBOT_MODELS.UNICYCLE].omegaMax > 0);
    assert.ok(config.nominal[ROBOT_MODELS.SINGLE_INTEGRATOR].goalGain > 0);
    assert.ok(config.nominal[ROBOT_MODELS.UNICYCLE].turnGain > 0);
    assert.equal(config.world.dt, 0.1);
    assert.equal(config.robotModels[ROBOT_MODELS.SINGLE_INTEGRATOR].vMax, 1.5);
    assert.equal(config.robotModels[ROBOT_MODELS.SINGLE_INTEGRATOR].goalTolerance, 0.3);
    assert.equal(config.robotModels[ROBOT_MODELS.SINGLE_INTEGRATOR].goalMinDistance, 8.0);
    assert.equal(config.robotModels[ROBOT_MODELS.UNICYCLE].vMin, -1.5);
    assert.equal(config.robotModels[ROBOT_MODELS.UNICYCLE].vMax, 1.5);
    assert.equal(config.robotModels[ROBOT_MODELS.UNICYCLE].omegaMax, 1.57);
    assert.equal(config.robotModels[ROBOT_MODELS.UNICYCLE].goalTolerance, 0.6);
    assert.equal(config.robotModels[ROBOT_MODELS.UNICYCLE].goalMinDistance, 6.0);
    assert.equal(config.obstacle.defaultRadius, 0.4);
    assert.equal(config.obstacle.speedMin, 0.5);
    assert.equal(config.obstacle.speedCap, 1.5);
    assert.equal(config.obstacle.placementMargin, 0.25);
    assert.ok(config.world.width > 0);
    assert.ok(config.world.height > 0);
    assert.equal(config.policy.graphObstacleBudget, 20);
    assert.equal(config.policy.qpObstacleCount, 3);
    assert.deepEqual(
        Object.keys(config.policy.manifestUrls).sort(),
        Object.values(PLAYGROUND_METHODS).sort()
    );
    for (const manifests of Object.values(config.policy.manifestUrls)) {
        assert.deepEqual(Object.keys(manifests).sort(), Object.values(ROBOT_MODELS).sort());
    }
    assert.equal(config.obstacle.randomCount, 20);
    assert.ok(config.world.dt > 0);
    assert.equal('quad3d' in config, false);
    assert.equal('safety' in config, false);
});

check('random obstacle preferred speeds match the training range', () => {
    const config = createScenarioConfig();
    const simulation = new PlaygroundSimulation(config);
    assert.equal(simulation.obstacles.length, 20);
    for (const obstacle of simulation.obstacles) {
        const speed = Math.hypot(obstacle.vx, obstacle.vy);
        assert.ok(speed >= 0.5 - EPSILON);
        assert.ok(speed <= 1.5 + EPSILON);
        nearlyEqual(obstacle.radius, 0.4);
    }
});

check('random obstacle count regenerates the complete scene at the requested size', () => {
    const config = createScenarioConfig();
    const simulation = new PlaygroundSimulation(config);

    for (const count of [0, 5, 50]) {
        simulation.time = 3;
        simulation.trail.push({ x: 4, y: 5 });
        simulation.setPaused(true);
        simulation.setRandomObstacleCount(count);
        simulation.randomizeScene();

        assert.equal(simulation.obstacles.length, count);
        assert.equal(simulation.time, 0);
        assert.equal(simulation.paused, false);
        assert.equal(simulation.trail.length, 1);
    }
});

check('the scene remains frozen while the active policy weights load', () => {
    const config = createScenarioConfig();
    config.obstacle.randomCount = 0;
    const simulation = new PlaygroundSimulation(config);
    simulation.setGoal({ x: 20, y: 7.5 });
    simulation.obstacles = [simulation.makeObstacle({
        id: 'loading-obstacle',
        x: 10,
        y: 10,
        radius: 0.4,
        vx: 0.5,
        vy: 0
    })];
    simulation.resetVehicle();

    const before = structuredClone({
        robot: simulation.robot,
        obstacles: simulation.obstacles,
        time: simulation.time,
        policyFrame: simulation.policyFrame,
        trail: simulation.trail
    });
    assert.equal(simulation.getSnapshot().controllerMode, 'policy-loading');
    assert.deepEqual(simulation.getSnapshot().controller.solve.u, [0, 0]);

    simulation.step();

    assert.deepEqual({
        robot: simulation.robot,
        obstacles: simulation.obstacles,
        time: simulation.time,
        policyFrame: simulation.policyFrame,
        trail: simulation.trail
    }, before);
    assert.equal(simulation.getSnapshot().status, 'loading');

    simulation.setPolicyController(
        PLAYGROUND_METHODS.DIFF_CVAR_RL,
        ROBOT_MODELS.UNICYCLE,
        makeReadyDiffCvarPolicy(ROBOT_MODELS.UNICYCLE)
    );
    assert.deepEqual({
        robot: simulation.robot,
        obstacles: simulation.obstacles,
        time: simulation.time,
        policyFrame: simulation.policyFrame,
        trail: simulation.trail
    }, before);
    assert.equal(simulation.getSnapshot().policyState.status, 'ready');
    assert.equal(simulation.getSnapshot().controllerMode, 'rl-diff-cvar');
    simulation.step();
    nearlyEqual(simulation.time, config.world.dt);
    nearlyEqual(simulation.robot.x, before.robot.x + 0.4 * config.world.dt);
    nearlyEqual(simulation.obstacles[0].x, before.obstacles[0].x + 0.5 * config.world.dt);
    assert.equal(simulation.getSnapshot().status, 'running');
});

check('an explicit pause survives policy loading completion', () => {
    const config = createScenarioConfig();
    config.obstacle.randomCount = 0;
    const simulation = new PlaygroundSimulation(config);
    simulation.setPaused(true);
    const before = structuredClone(simulation.robot);

    simulation.setPolicyController(
        PLAYGROUND_METHODS.DIFF_CVAR_RL,
        ROBOT_MODELS.UNICYCLE,
        makeReadyDiffCvarPolicy(ROBOT_MODELS.UNICYCLE)
    );
    simulation.step();

    assert.equal(simulation.paused, true);
    assert.equal(simulation.getSnapshot().status, 'paused');
    assert.equal(simulation.time, 0);
    assert.deepEqual(simulation.robot, before);
});

check('dynamics enforce the training-environment action limits', () => {
    const config = createScenarioConfig();
    config.obstacle.randomCount = 0;
    const simulation = new PlaygroundSimulation(config);

    simulation.applyControl([10, 10]);
    nearlyEqual(simulation.robot.v, 1.5);
    nearlyEqual(simulation.robot.theta, 1.57 * config.world.dt);

    simulation.setRobotModel(ROBOT_MODELS.SINGLE_INTEGRATOR);
    simulation.applyControl([3, 4]);
    nearlyEqualVector([simulation.robot.vx, simulation.robot.vy], [0.9, 1.2]);
    nearlyEqual(simulation.robot.v, 1.5);
    nearlyEqual(simulation.robot.theta, 0);

    simulation.resetVehicle();
    simulation.setPolicyController(
        PLAYGROUND_METHODS.DIFF_CVAR_RL,
        ROBOT_MODELS.SINGLE_INTEGRATOR,
        makeReadyDiffCvarPolicy(ROBOT_MODELS.SINGLE_INTEGRATOR, [1.5, 1.5])
    );
    simulation.step();
    const diagonalComponent = 1.5 / Math.sqrt(2);
    nearlyEqualVector(
        [simulation.robot.vx, simulation.robot.vy],
        [diagonalComponent, diagonalComponent]
    );
    nearlyEqual(simulation.robot.v, 1.5);

    simulation.setPolicyController(
        PLAYGROUND_METHODS.RL,
        ROBOT_MODELS.SINGLE_INTEGRATOR,
        {
            method: 'ppo_gnn',
            robotType: ROBOT_MODELS.SINGLE_INTEGRATOR,
            reset() {},
            infer() {
                return {
                    method: 'ppo_gnn',
                    robotType: ROBOT_MODELS.SINGLE_INTEGRATOR,
                    policyMean: [1.5, 1.5],
                    executedAction: [1.5, 1.5],
                    worldVelocity: [1.5, 1.5],
                    selectedObstacleIds: [],
                    omittedObstacleIds: [],
                    activeObstacleCount: 0,
                    historyLength: 3,
                    obstacleSlots: 20,
                    graph: {
                        obstacleIds: [],
                        currentNodes: [],
                        currentDirectedEdgeCount: 0
                    },
                    inferenceMs: 0
                };
            }
        }
    );
    simulation.setMethod(PLAYGROUND_METHODS.RL);
    simulation.step();
    nearlyEqualVector(
        [simulation.robot.vx, simulation.robot.vy],
        [diagonalComponent, diagonalComponent]
    );
    nearlyEqual(simulation.robot.v, 1.5);
});

check('single-integrator nominal controller moves directly toward the goal', () => {
    const { config, simulation } = createEmptySimulation();
    simulation.setGoal({ x: 5, y: 9.5 });

    const control = simulation.evaluateController().solve.u;
    const rawVelocity = [3.2, 1.6];
    const rawMagnitude = Math.hypot(...rawVelocity);
    const speedLimit = config.nominal[ROBOT_MODELS.SINGLE_INTEGRATOR].speedLimit;
    const expected = rawVelocity.map((value) => value * speedLimit / rawMagnitude);
    nearlyEqualVector(control, expected);

    const start = { ...simulation.robot };
    simulation.applyControl(control);
    nearlyEqual(simulation.robot.x, start.x + control[0] * config.world.dt);
    nearlyEqual(simulation.robot.y, start.y + control[1] * config.world.dt);
    nearlyEqual(simulation.robot.v, speedLimit);
    nearlyEqual(simulation.robot.theta, 0);

    simulation.resetVehicle();
    simulation.setGoal({ x: 12, y: 10 });
    const initialDistance = Math.hypot(
        simulation.goal.x - simulation.robot.x,
        simulation.goal.y - simulation.robot.y
    );
    for (let step = 0; step < 25; step += 1) {
        simulation.step();
    }
    const finalDistance = Math.hypot(
        simulation.goal.x - simulation.robot.x,
        simulation.goal.y - simulation.robot.y
    );
    assert.ok(finalDistance < initialDistance);
    assert.equal(simulation.failure, null);
});

check('unicycle nominal controller and three-state dynamics turn toward the goal', () => {
    const { config, simulation } = createEmptySimulation();
    simulation.setRobotModel(ROBOT_MODELS.UNICYCLE);
    simulation.setGoal({ x: 9, y: 12 });

    const initialDistance = Math.hypot(
        simulation.goal.x - simulation.robot.x,
        simulation.goal.y - simulation.robot.y
    );
    const nominalControl = simulation.evaluateController().solve.u;
    assert.ok(nominalControl[0] > 0);
    assert.ok(nominalControl[0] <= config.robotModels[ROBOT_MODELS.UNICYCLE].vMax);
    assert.ok(nominalControl[1] > 0);
    assert.ok(nominalControl[1] <= config.robotModels[ROBOT_MODELS.UNICYCLE].omegaMax);

    const start = { ...simulation.robot };
    const directControl = [1.2, 0.5];
    simulation.applyControl(directControl);
    const expectedTheta = directControl[1] * config.world.dt;
    nearlyEqual(simulation.robot.theta, expectedTheta);
    nearlyEqual(
        simulation.robot.x,
        start.x + directControl[0] * Math.cos(start.theta) * config.world.dt
    );
    nearlyEqual(
        simulation.robot.y,
        start.y + directControl[0] * Math.sin(start.theta) * config.world.dt
    );

    simulation.resetVehicle();
    simulation.setGoal({ x: 9, y: 12 });
    for (let step = 0; step < 30; step += 1) {
        simulation.step();
    }
    const finalDistance = Math.hypot(
        simulation.goal.x - simulation.robot.x,
        simulation.goal.y - simulation.robot.y
    );
    assert.ok(finalDistance < initialDistance);
    assert.ok(simulation.robot.theta > 0);
    assert.equal(simulation.robotModel, ROBOT_MODELS.UNICYCLE);
    assert.equal(simulation.failure, null);
});

check('nominal controls are obstacle-blind for both dynamics', () => {
    for (const model of Object.values(ROBOT_MODELS)) {
        const { simulation } = createEmptySimulation();
        simulation.setRobotModel(model);
        simulation.setGoal({ x: 11, y: 10 });
        const withoutObstacle = simulation.evaluateController().solve.u;

        simulation.obstacles = [
            simulation.makeObstacle({
                x: simulation.robot.x + 0.9,
                y: simulation.robot.y,
                radius: 0.5,
                vx: -1,
                vy: 0
            })
        ];
        const withObstacle = simulation.evaluateController();

        nearlyEqualVector(withObstacle.solve.u, withoutObstacle);
        assert.deepEqual(withObstacle.constrainedObstacles, []);
        assert.deepEqual(withObstacle.overlayObstacles, []);
        assert.deepEqual(withObstacle.overlays, []);
        assert.equal(withObstacle.controllerMode, 'nominal-fallback');
    }
});

check('robot-specific random goals match the checkpoint minimum distances', () => {
    const config = createScenarioConfig();
    config.obstacle.randomCount = 0;
    const simulation = new PlaygroundSimulation(config);
    for (const model of Object.values(ROBOT_MODELS)) {
        simulation.setRobotModel(model);
        const start = config.startByModel[model];
        const minimum = config.robotModels[model].goalMinDistance;

        simulation.randomizeScene();
        assert.ok(Math.hypot(
            simulation.goal.x - start.x,
            simulation.goal.y - start.y
        ) >= minimum - EPSILON);

        simulation.goal = { x: start.x, y: start.y, theta: 0 };
        simulation.triggerSuccess();
        assert.ok(Math.hypot(
            simulation.goal.x - simulation.robot.x,
            simulation.goal.y - simulation.robot.y
        ) >= minimum - EPSILON);
    }
});

check('goal success uses each checkpoint tolerance with a strict comparison', () => {
    for (const model of Object.values(ROBOT_MODELS)) {
        const config = createScenarioConfig();
        config.obstacle.randomCount = 0;
        const tolerance = config.robotModels[model].goalTolerance;

        const runAtDistance = (goalDistance) => {
            const simulation = new PlaygroundSimulation(config);
            makePoliciesUnavailable(simulation);
            simulation.setRobotModel(model);
            simulation.clearObstacles();
            simulation.getCurrentControlParams().speedLimit = 0;
            simulation.setGoal({
                x: simulation.robot.x + goalDistance,
                y: simulation.robot.y
            });
            simulation.chooseRandomGoal = () => ({ x: 19, y: 13, theta: 0 });
            simulation.step();
            return simulation.goal;
        };

        assert.deepEqual(runAtDistance(tolerance - 1e-6), { x: 19, y: 13, theta: 0 });
        assert.notDeepEqual(runAtDistance(tolerance), { x: 19, y: 13, theta: 0 });
        assert.notDeepEqual(runAtDistance(tolerance + 1e-6), { x: 19, y: 13, theta: 0 });
    }
});

check('model switching preserves the scene and resets the vehicle', () => {
    const { config, simulation } = createEmptySimulation();
    simulation.setGoal({ x: 17, y: 3 });
    assert.equal(simulation.spawnObstacle({
        x: 10,
        y: 2,
        radius: 0.5,
        vx: 0.4,
        vy: -0.2
    }), true);
    simulation.setControlParam('speedLimit', 1.25);
    simulation.step();

    const goalBeforeSwitch = { ...simulation.goal };
    const obstacleBeforeSwitch = { ...simulation.obstacles[0] };
    simulation.setRobotModel(ROBOT_MODELS.UNICYCLE);

    assert.equal(simulation.robotModel, ROBOT_MODELS.UNICYCLE);
    assert.deepEqual(simulation.goal, goalBeforeSwitch);
    assert.deepEqual(simulation.obstacles[0], obstacleBeforeSwitch);
    assert.deepEqual(
        simulation.robot,
        config.startByModel[ROBOT_MODELS.UNICYCLE]
    );
    assert.equal(simulation.time, 0);
    assert.equal(simulation.trail.length, 1);
    assert.equal(simulation.failure, null);
    assert.equal(simulation.paused, false);

    simulation.setControlParam('turnGain', 1.1);
    simulation.setRobotModel(ROBOT_MODELS.SINGLE_INTEGRATOR);
    assert.equal(simulation.getCurrentControlParams().speedLimit, 1.25);
    simulation.setRobotModel(ROBOT_MODELS.UNICYCLE);
    assert.equal(simulation.getCurrentControlParams().turnGain, 1.1);
});

check('model switching selects independent trained policy runtimes', () => {
    const config = createScenarioConfig();
    config.obstacle.randomCount = 0;
    const simulation = new PlaygroundSimulation(config);
    simulation.clearObstacles();
    simulation.setGoal({ x: 20, y: 7.5 });

    const makePolicy = (robotType, executedAction) => {
        const state = { resets: 0, inferences: 0 };
        return {
            method: 'diff_cvar_rl',
            state,
            reset() {
                state.resets += 1;
            },
            infer() {
                state.inferences += 1;
                return {
                    robotType,
                    nominalBodyVelocity: [0.5, 0],
                    nominalWorldVelocity: [0.5, 0],
                    rawPolicyControl: [...executedAction],
                    executedAction: [...executedAction],
                    filteredWorldVelocity: [0.5, 0],
                    betaById: {},
                    betaRange: { min: 0.05, max: 0.4 },
                    rSafeById: {},
                    inferenceMs: 0,
                    graph: {
                        obstacleIds: [],
                        currentNodes: [],
                        currentDirectedEdgeCount: 0
                    },
                    qp: {
                        selectedObstacleIds: [],
                        selectedObstacles: [],
                        slacks: [],
                        diagnostics: {
                            status: 'solved',
                            feasible: true,
                            maximumConstraintViolation: 0
                        }
                    }
                };
            }
        };
    };

    const unicyclePolicy = makePolicy(ROBOT_MODELS.UNICYCLE, [0.4, 0.1]);
    const siPolicy = makePolicy(ROBOT_MODELS.SINGLE_INTEGRATOR, [0.2, -0.3]);
    assert.throws(
        () => simulation.setPolicyController(
            PLAYGROUND_METHODS.DIFF_CVAR_RL,
            ROBOT_MODELS.SINGLE_INTEGRATOR,
            { method: 'diff_cvar_rl', robotType: ROBOT_MODELS.UNICYCLE }
        ),
        /does not match robot model/
    );
    simulation.setPolicyController(
        PLAYGROUND_METHODS.DIFF_CVAR_RL,
        ROBOT_MODELS.UNICYCLE,
        unicyclePolicy
    );
    simulation.setPolicyController(
        PLAYGROUND_METHODS.DIFF_CVAR_RL,
        ROBOT_MODELS.SINGLE_INTEGRATOR,
        siPolicy
    );

    assert.equal(simulation.robotModel, ROBOT_MODELS.UNICYCLE);
    assert.deepEqual(simulation.evaluateController().solve.u, [0.4, 0.1]);
    assert.equal(simulation.getSnapshot().policyState.status, 'ready');

    simulation.setRobotModel(ROBOT_MODELS.SINGLE_INTEGRATOR);
    assert.deepEqual(simulation.evaluateController().solve.u, [0.2, -0.3]);
    assert.equal(simulation.evaluateController().controllerMode, 'rl-diff-cvar');
    assert.ok(siPolicy.state.resets >= 2);

    const siInferences = siPolicy.state.inferences;
    simulation.setRobotModel(ROBOT_MODELS.UNICYCLE);
    assert.deepEqual(simulation.evaluateController().solve.u, [0.4, 0.1]);
    assert.equal(siPolicy.state.inferences, siInferences);
    assert.ok(unicyclePolicy.state.resets >= 2);
});

check('method switching preserves the scene and activates plain PPO-GNN', () => {
    const config = createScenarioConfig();
    config.obstacle.randomCount = 0;
    const simulation = new PlaygroundSimulation(config);
    simulation.clearObstacles();
    simulation.setGoal({ x: 18, y: 11 });
    simulation.obstacles = [simulation.makeObstacle({
        id: 'keep-me',
        x: 9,
        y: 5,
        radius: 0.4,
        vx: 0.2,
        vy: 0
    })];
    const rlPolicy = {
        method: 'ppo_gnn',
        robotType: ROBOT_MODELS.UNICYCLE,
        resetCount: 0,
        reset() {
            this.resetCount += 1;
        },
        infer() {
            return {
                method: 'ppo_gnn',
                robotType: ROBOT_MODELS.UNICYCLE,
                policyMean: [0.2, -0.1],
                executedAction: [0.3, -0.2],
                worldVelocity: [0.3, 0],
                selectedObstacleIds: ['keep-me'],
                omittedObstacleIds: [],
                activeObstacleCount: 1,
                historyLength: 3,
                obstacleSlots: 20,
                graph: {
                    obstacleIds: ['keep-me'],
                    currentNodes: [],
                    currentDirectedEdgeCount: 0
                },
                inferenceMs: 0
            };
        }
    };
    simulation.setPolicyController(
        PLAYGROUND_METHODS.RL,
        ROBOT_MODELS.UNICYCLE,
        rlPolicy
    );
    simulation.robot.x = 7;
    simulation.time = 4;
    simulation.trail.push({ x: 7, y: 7 });

    simulation.setMethod(PLAYGROUND_METHODS.RL);
    const snapshot = simulation.getSnapshot();
    assert.equal(snapshot.method, PLAYGROUND_METHODS.RL);
    assert.equal(snapshot.controllerMode, 'rl-ppo-gnn');
    assert.deepEqual(snapshot.controller.solve.u, [0.3, -0.2]);
    assert.deepEqual(snapshot.goal, { x: 18, y: 11, theta: 0 });
    assert.deepEqual(snapshot.obstacles.map((obstacle) => obstacle.id), ['keep-me']);
    assert.deepEqual(snapshot.robot, config.startByModel[ROBOT_MODELS.UNICYCLE]);
    assert.equal(snapshot.time, 0);
    assert.equal(snapshot.trail.length, 1);
    assert.equal(snapshot.controller.policy.architecture, 'PPO-GNN');
    assert.ok(rlPolicy.resetCount >= 1);

    assert.throws(() => simulation.setMethod('unknown'), /Unknown playground method/);
});

check('dynamic obstacles bounce at every world boundary', () => {
    const { config, simulation } = createEmptySimulation();
    const radius = config.obstacle.defaultRadius;
    simulation.obstacles = [
        simulation.makeObstacle({
            x: config.world.width - radius - 0.01,
            y: 4,
            radius,
            vx: 1,
            vy: 0
        }),
        simulation.makeObstacle({
            x: 5,
            y: radius + 0.01,
            radius,
            vx: 0,
            vy: -1
        })
    ];

    simulation.stepObstacles();
    nearlyEqual(simulation.obstacles[0].x, config.world.width - radius);
    assert.ok(simulation.obstacles[0].vx < 0);
    nearlyEqual(simulation.obstacles[1].y, radius);
    assert.ok(simulation.obstacles[1].vy > 0);

    simulation.setObstacleSpeedCap(0.25);
    for (const obstacle of simulation.obstacles) {
        assert.ok(Math.hypot(obstacle.vx, obstacle.vy) <= 0.25 + EPSILON);
    }
});

check('RL history frames use synchronous 0.1-second transitions', () => {
    const config = createScenarioConfig();
    config.obstacle.randomCount = 0;
    const simulation = new PlaygroundSimulation(config);
    simulation.clearObstacles();
    simulation.setGoal({ x: 20, y: 7.5 });
    simulation.obstacles = [
        simulation.makeObstacle({
            x: 10,
            y: 4,
            radius: 0.5,
            vx: 1,
            vy: 0
        })
    ];

    const scenes = [];
    let resetCount = 0;
    const policy = {
        method: 'diff_cvar_rl',
        reset() {
            resetCount += 1;
        },
        infer(scene) {
            scenes.push(structuredClone(scene));
            return {
                nominalBodyVelocity: [1, 0],
                nominalWorldVelocity: [1, 0],
                rawPolicyControl: [1, 0],
                executedAction: [1, 0],
                filteredWorldVelocity: [1, 0],
                betaById: {},
                rSafeById: {},
                inferenceMs: 0,
                graph: {
                    obstacleIds: [],
                    currentNodes: [],
                    currentDirectedEdgeCount: 0
                },
                qp: {
                    selectedObstacleIds: [],
                    selectedObstacles: [],
                    slacks: [],
                    diagnostics: {
                        status: 'solved',
                        feasible: true,
                        maximumConstraintViolation: 0
                    }
                }
            };
        }
    };
    simulation.setPolicyController(
        PLAYGROUND_METHODS.DIFF_CVAR_RL,
        ROBOT_MODELS.UNICYCLE,
        policy
    );
    const before = scenes.at(-1);
    simulation.step();
    const after = scenes.at(-1);

    assert.equal(config.world.dt, 0.1);
    assert.notEqual(after.frameKey, before.frameKey);
    nearlyEqual(after.robot.x - before.robot.x, config.world.dt);
    nearlyEqual(after.obstacles[0].x - before.obstacles[0].x, config.world.dt);

    const resetsBeforeEdit = resetCount;
    assert.equal(simulation.spawnObstacle({
        x: 6,
        y: 2,
        radius: 0.5,
        vx: 0,
        vy: 0
    }), true);
    assert.equal(resetCount, resetsBeforeEdit + 1);
    assert.ok(scenes.at(-1).frameKey.endsWith(':0'));

    simulation.policyFrame = 43;
    simulation.refreshDiagnostics();
    assert.ok(scenes.at(-1).frameKey.endsWith(':43'));
});

check('a collision pauses the run and resetVehicle restarts it', () => {
    const { simulation } = createEmptySimulation();
    simulation.obstacles = [
        simulation.makeObstacle({
            x: simulation.robot.x + 0.15,
            y: simulation.robot.y,
            radius: 0.5,
            vx: 0,
            vy: 0
        })
    ];

    simulation.step();
    assert.equal(simulation.failure?.reason, 'collision');
    assert.equal(simulation.paused, true);
    assert.equal(simulation.status, undefined);
    assert.equal(simulation.getSnapshot().status, 'collision');
    const stoppedAt = simulation.time;
    simulation.step();
    nearlyEqual(simulation.time, stoppedAt);

    simulation.resetVehicle();
    assert.equal(simulation.failure, null);
    assert.equal(simulation.paused, false);
    assert.equal(simulation.getSnapshot().status, 'running');
    assert.equal(simulation.time, 0);
    assert.equal(simulation.trail.length, 1);
    assert.equal(simulation.obstacles.length, 1);
});

let passed = 0;
for (const { name, test } of checks) {
    try {
        test();
        passed += 1;
        console.log(`✓ ${name}`);
    } catch (error) {
        console.error(`✗ ${name}`);
        throw error;
    }
}

console.log(`\n${passed}/${checks.length} smoke checks passed.`);
