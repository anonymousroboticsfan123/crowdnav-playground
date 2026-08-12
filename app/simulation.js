import { PLAYGROUND_METHODS, ROBOT_MODELS } from './config.js';
import { angleNormalize, clamp, clampMagnitude, distance } from './math.js';

function createObstacleIdFactory() {
    let nextId = 1;
    return () => {
        const id = `obs-${nextId}`;
        nextId += 1;
        return id;
    };
}

function cloneRobotState(source) {
    const vx = source.vx ?? 0;
    const vy = source.vy ?? 0;
    return {
        x: source.x,
        y: source.y,
        vx,
        vy,
        theta: source.theta ?? Math.atan2(vy, vx),
        v: source.v ?? Math.hypot(vx, vy)
    };
}

function getTimestampMs() {
    return typeof performance !== 'undefined' ? performance.now() : Date.now();
}

export class PlaygroundSimulation {
    constructor(config) {
        this.config = config;
        this.robotModel = config.defaultRobotModel;
        this.method = config.defaultMethod;
        this.controlParamsByModel = Object.fromEntries(
            Object.entries(config.nominal).map(([model, params]) => [model, { ...params }])
        );
        this.obstacleSpeedCap = config.obstacle.speedCap;
        this.randomObstacleCount = config.obstacle.randomCount;
        this.makeObstacleId = createObstacleIdFactory();
        this.paused = false;
        this.failure = null;
        this.time = 0;
        this.trail = [];
        this.lastStatus = 'running';
        this.goal = { ...config.goal };
        this.robot = cloneRobotState(config.start);
        this.obstacles = [];
        this.policyControllers = Object.fromEntries(
            Object.keys(config.policy.manifestUrls).map((method) => [
                method,
                Object.fromEntries(Object.keys(config.robotModels).map((model) => [model, null]))
            ])
        );
        this.policyStates = Object.fromEntries(
            Object.keys(config.policy.manifestUrls).map((method) => [
                method,
                Object.fromEntries(Object.keys(config.robotModels).map((model) => [model, {
                    status: 'loading',
                    message: 'Loading trained policy weights…'
                }]))
            ])
        );
        this.policyEpisode = 0;
        this.policyFrame = 0;
        this.controllerSnapshot = this.createControllerSnapshot([0, 0], [0, 0]);
        this.randomizeScene();
    }

    getCurrentRobotSpec() {
        return this.config.robotModels[this.robotModel];
    }

    getCurrentControlParams() {
        return this.controlParamsByModel[this.robotModel];
    }

    getCurrentPolicyController() {
        return this.policyControllers[this.method][this.robotModel];
    }

    getCurrentPolicyState() {
        return this.policyStates[this.method][this.robotModel];
    }

    isCurrentPolicyLoading() {
        return !this.getCurrentPolicyController()
            && this.getCurrentPolicyState().status === 'loading';
    }

    getReachThreshold() {
        return this.getCurrentRobotSpec().goalTolerance;
    }

    getGoalMinDistance() {
        return this.getCurrentRobotSpec().goalMinDistance;
    }

    createControllerSnapshot(uRef, u, solveMs = null) {
        const nearestObstacleDistance = this.obstacles.length > 0
            ? Math.min(...this.obstacles.map((obstacle) => distance(obstacle, this.robot) - obstacle.radius - this.getCurrentRobotSpec().radius))
            : null;
        return {
            nominal: { uRef: [...uRef], distance: distance(this.robot, this.goal) },
            solve: {
                u: [...u],
                status: 'nominal',
                feasible: true,
                minMargin: 0,
                activeSet: [],
                slack: 0,
                solveMs
            },
            uRef: [...uRef],
            controllerMode: 'nominal',
            constrainedObstacles: [],
            overlayObstacles: [],
            overlays: [],
            nearestObstacleDistance,
            minBarrier: null
        };
    }

    createPolicyLoadingSnapshot() {
        const snapshot = this.createControllerSnapshot([0, 0], [0, 0]);
        snapshot.solve.status = 'loading';
        snapshot.policy = { ...this.getCurrentPolicyState() };
        snapshot.controllerMode = 'policy-loading';
        return snapshot;
    }

    setPolicyController(method, robotModel, controller) {
        if (!this.policyControllers[method]) {
            throw new Error(`Unknown playground method: ${method}`);
        }
        if (!(robotModel in this.policyControllers[method])) {
            throw new Error(`Unknown robot model: ${robotModel}`);
        }
        if (controller?.robotType && controller.robotType !== robotModel) {
            throw new Error(
                `Policy type ${controller.robotType} does not match robot model ${robotModel}`
            );
        }
        const expectedControllerMethod = method === PLAYGROUND_METHODS.RL
            ? 'ppo_gnn'
            : 'diff_cvar_rl';
        if (controller && controller.method !== expectedControllerMethod) {
            throw new Error(
                `Policy method ${controller.method} does not match playground method ${method}`
            );
        }
        this.policyControllers[method][robotModel] = controller;
        this.policyStates[method][robotModel] = {
            status: controller ? 'ready' : 'unavailable',
            message: controller ? 'Trained actor loaded' : 'Policy unavailable'
        };
        if (method === this.method && robotModel === this.robotModel) {
            if (this.lastStatus === 'loading') {
                this.lastStatus = this.paused ? 'paused' : 'running';
            }
            this.resetPolicyHistory();
            this.refreshDiagnostics();
        } else {
            controller?.reset?.();
        }
    }

    setPolicyError(method, robotModel, error) {
        if (!this.policyControllers[method]) {
            throw new Error(`Unknown playground method: ${method}`);
        }
        if (!(robotModel in this.policyControllers[method])) {
            throw new Error(`Unknown robot model: ${robotModel}`);
        }
        this.policyControllers[method][robotModel] = null;
        this.policyStates[method][robotModel] = {
            status: 'error',
            message: error instanceof Error ? error.message : String(error)
        };
        if (method === this.method && robotModel === this.robotModel) {
            if (this.lastStatus === 'loading') {
                this.lastStatus = this.paused ? 'paused' : 'running';
            }
            this.refreshDiagnostics();
        }
    }

    resetPolicyHistory() {
        this.policyEpisode += 1;
        this.policyFrame = 0;
        this.getCurrentPolicyController()?.reset?.();
    }

    makeObstacle(obstacle) {
        const velocity = clampMagnitude([obstacle.vx ?? 0, obstacle.vy ?? 0], this.obstacleSpeedCap);
        return {
            id: obstacle.id ?? this.makeObstacleId(),
            x: obstacle.x,
            y: obstacle.y,
            radius: obstacle.radius,
            vx: velocity[0],
            vy: velocity[1],
            source: obstacle.source ?? 'user',
            selected: Boolean(obstacle.selected)
        };
    }

    resetVehicle({ clearTrail = true } = {}) {
        const startState = this.config.startByModel?.[this.robotModel] ?? this.config.start;
        this.robot = cloneRobotState(startState);
        this.resetPolicyHistory();
        this.time = 0;
        this.failure = null;
        this.paused = false;
        this.lastStatus = 'running';
        if (clearTrail) {
            this.trail = [];
        }
        this.pushTrailPoint();
        this.refreshDiagnostics();
    }

    loadReferenceScene() {
        this.goal = { ...this.config.goal };
        this.clearObstacles();
        this.resetVehicle();
    }

    randomizeScene() {
        const generated = [];
        const startState = this.config.startByModel?.[this.robotModel] ?? this.config.start;
        this.goal = this.chooseRandomGoal([], startState);
        const targetCount = Math.max(0, this.randomObstacleCount);
        const maxAttempts = Math.max(1, targetCount) * 50;
        let attempts = 0;

        while (generated.length < targetCount && attempts < maxAttempts) {
            attempts += 1;
            const radius = this.config.obstacle.defaultRadius;
            const obstacle = {
                x: radius + Math.random() * (this.config.world.width - 2 * radius),
                y: radius + Math.random() * (this.config.world.height - 2 * radius),
                radius,
                vx: 0,
                vy: 0,
                source: 'random'
            };

            const speedFloor = Math.min(
                this.config.obstacle.speedMin ?? 0,
                this.obstacleSpeedCap
            );
            const speed = speedFloor
                + Math.random() * (this.obstacleSpeedCap - speedFloor);
            const heading = Math.random() * Math.PI * 2;
            obstacle.vx = Math.cos(heading) * speed;
            obstacle.vy = Math.sin(heading) * speed;

            const startDistance = Math.hypot(obstacle.x - this.config.start.x, obstacle.y - this.config.start.y);
            const goalDistance = Math.hypot(obstacle.x - this.goal.x, obstacle.y - this.goal.y);
            if (startDistance < this.config.obstacle.protectedStartRadius) {
                continue;
            }
            if (goalDistance < this.config.obstacle.protectedGoalRadius) {
                continue;
            }
            const overlaps = generated.some((existing) => {
                const centerDistance = Math.hypot(existing.x - obstacle.x, existing.y - obstacle.y);
                return centerDistance
                    < existing.radius + obstacle.radius + this.config.obstacle.placementMargin;
            });
            if (!overlaps) {
                generated.push(this.makeObstacle(obstacle));
            }
        }

        this.obstacles = generated;
        this.resetVehicle();
    }

    clearObstacles() {
        this.obstacles = [];
        this.resetPolicyHistory();
        this.failure = null;
        this.paused = false;
        this.refreshDiagnostics();
    }

    setGoal(point) {
        this.goal = {
            x: clamp(point.x, 0.25, this.config.world.width - 0.25),
            y: clamp(point.y, 0.25, this.config.world.height - 0.25),
            theta: 0
        };
        this.failure = null;
        this.paused = false;
        this.lastStatus = 'running';
        this.resetPolicyHistory();
        this.refreshDiagnostics();
    }

    setRobotModel(model) {
        if (!this.config.robotModels[model] || this.robotModel === model) {
            return;
        }
        this.robotModel = model;
        this.resetVehicle();
    }

    setMethod(method) {
        if (!this.policyControllers[method]) {
            throw new Error(`Unknown playground method: ${method}`);
        }
        if (this.method === method) {
            return;
        }
        this.method = method;
        this.resetVehicle();
    }

    setPaused(value) {
        this.paused = value;
        this.lastStatus = this.paused ? 'paused' : 'running';
    }

    togglePaused() {
        this.setPaused(!this.paused);
    }

    setObstacleSpeedCap(value) {
        this.obstacleSpeedCap = value;
        for (const obstacle of this.obstacles) {
            const clipped = clampMagnitude([obstacle.vx, obstacle.vy], value);
            obstacle.vx = clipped[0];
            obstacle.vy = clipped[1];
        }
        this.resetPolicyHistory();
        this.refreshDiagnostics();
    }

    setRandomObstacleCount(value) {
        this.randomObstacleCount = value;
    }

    setControlParam(key, value) {
        this.getCurrentControlParams()[key] = value;
        this.refreshDiagnostics();
    }

    chooseRandomGoal(obstacles = this.obstacles, robotState = this.robot) {
        const margin = this.config.goal.samplingMargin;
        const maxAttempts = 80;
        for (let attempt = 0; attempt < maxAttempts; attempt += 1) {
            const candidate = {
                x: margin + Math.random() * (this.config.world.width - margin * 2),
                y: margin + Math.random() * (this.config.world.height - margin * 2),
                theta: 0
            };
            const distanceToRobot = Math.hypot(candidate.x - robotState.x, candidate.y - robotState.y);
            if (distanceToRobot < this.getGoalMinDistance()) {
                continue;
            }
            const overlapsObstacle = obstacles.some((obstacle) => (
                Math.hypot(candidate.x - obstacle.x, candidate.y - obstacle.y) < obstacle.radius + this.config.obstacle.protectedGoalRadius
            ));
            if (!overlapsObstacle) {
                return candidate;
            }
        }
        return { ...this.config.goal };
    }

    triggerSuccess() {
        this.failure = null;
        this.goal = this.chooseRandomGoal(this.obstacles, this.robot);
        this.lastStatus = 'running';
        this.resetPolicyHistory();
        this.refreshDiagnostics();
    }

    pushTrailPoint() {
        this.trail.push({ x: this.robot.x, y: this.robot.y });
        while (this.trail.length > this.config.trail.maxPoints) {
            this.trail.shift();
        }
    }

    canPlaceObstacle(candidate, { ignoreId = null } = {}) {
        const margin = this.config.obstacle.placementMargin;
        const robotSpec = this.getCurrentRobotSpec();
        if (
            candidate.x - candidate.radius < 0
            || candidate.x + candidate.radius > this.config.world.width
            || candidate.y - candidate.radius < 0
            || candidate.y + candidate.radius > this.config.world.height
        ) {
            return false;
        }

        const robotDistance = Math.hypot(candidate.x - this.robot.x, candidate.y - this.robot.y);
        if (robotDistance < candidate.radius + robotSpec.radius + margin) {
            return false;
        }

        for (const obstacle of this.obstacles) {
            if (obstacle.id === ignoreId) {
                continue;
            }
            const centerDistance = Math.hypot(candidate.x - obstacle.x, candidate.y - obstacle.y);
            if (centerDistance < candidate.radius + obstacle.radius + margin) {
                return false;
            }
        }

        return true;
    }

    spawnObstacle(obstacle) {
        const candidate = this.makeObstacle({
            ...obstacle,
            radius: obstacle.radius ?? this.config.obstacle.defaultRadius,
            source: obstacle.source ?? 'user'
        });
        if (!this.canPlaceObstacle(candidate)) {
            return false;
        }
        this.obstacles.push(candidate);
        this.resetPolicyHistory();
        this.refreshDiagnostics();
        return true;
    }

    removeObstacleAt(point, extraRadius = 0.2) {
        let removed = false;
        this.obstacles = this.obstacles.filter((obstacle) => {
            const isHit = Math.hypot(obstacle.x - point.x, obstacle.y - point.y) <= obstacle.radius + extraRadius;
            if (isHit) {
                removed = true;
            }
            return !isHit;
        });
        if (removed) {
            this.resetPolicyHistory();
            this.refreshDiagnostics();
        }
        return removed;
    }

    findObstacleAt(point, extraRadius = 0.2) {
        const matches = this.obstacles.filter((obstacle) => (
            Math.hypot(obstacle.x - point.x, obstacle.y - point.y) <= obstacle.radius + extraRadius
        ));
        if (matches.length === 0) {
            return null;
        }
        matches.sort((left, right) => (
            Math.hypot(left.x - point.x, left.y - point.y) - Math.hypot(right.x - point.x, right.y - point.y)
        ));
        return matches[0];
    }

    stepObstacles() {
        const dt = this.config.world.dt;
        for (const obstacle of this.obstacles) {
            obstacle.x += obstacle.vx * dt;
            obstacle.y += obstacle.vy * dt;

            if (obstacle.x - obstacle.radius < 0) {
                obstacle.x = obstacle.radius;
                obstacle.vx *= -1;
            } else if (obstacle.x + obstacle.radius > this.config.world.width) {
                obstacle.x = this.config.world.width - obstacle.radius;
                obstacle.vx *= -1;
            }

            if (obstacle.y - obstacle.radius < 0) {
                obstacle.y = obstacle.radius;
                obstacle.vy *= -1;
            } else if (obstacle.y + obstacle.radius > this.config.world.height) {
                obstacle.y = this.config.world.height - obstacle.radius;
                obstacle.vy *= -1;
            }
        }
    }

    checkCollision() {
        const robotSpec = this.getCurrentRobotSpec();
        return this.obstacles.some((obstacle) => (
            distance(obstacle, this.robot) < obstacle.radius + robotSpec.radius
        ));
    }

    evaluateNominalController(startedAt = getTimestampMs()) {
        const robotSpec = this.getCurrentRobotSpec();
        const params = this.getCurrentControlParams();
        const dx = this.goal.x - this.robot.x;
        const dy = this.goal.y - this.robot.y;
        const dist = Math.max(Math.hypot(dx, dy), 1e-6);
        const speedLimit = Math.min(params.speedLimit, robotSpec.vMax);

        if (this.robotModel === ROBOT_MODELS.UNICYCLE) {
            const desiredHeading = Math.atan2(dy, dx);
            const headingError = angleNormalize(desiredHeading - this.robot.theta);
            const speedReference = params.goalGain * dist;
            const turnReference = params.turnGain * headingError;
            const alignment = Math.max(0, Math.cos(headingError));
            const speed = clamp(speedReference * alignment, 0, speedLimit);
            const turnRateLimit = Math.min(params.turnRateLimit, robotSpec.omegaMax);
            const turnRate = clamp(turnReference, -turnRateLimit, turnRateLimit);
            return this.createControllerSnapshot(
                [speedReference, turnReference],
                [speed, turnRate],
                getTimestampMs() - startedAt
            );
        }

        const velocityReference = [
            params.goalGain * dx,
            params.goalGain * dy
        ];
        const velocity = clampMagnitude(velocityReference, speedLimit);
        return this.createControllerSnapshot(
            velocityReference,
            velocity,
            getTimestampMs() - startedAt
        );
    }

    evaluatePolicyController(startedAt = getTimestampMs()) {
        const policyController = this.getCurrentPolicyController();
        if (!policyController) {
            return null;
        }
        const controlPeriod = this.config.policy?.controlPeriod ?? this.config.world.dt;
        const controlFrame = Math.floor(
            this.policyFrame * this.config.world.dt / controlPeriod + 1e-9
        );
        const result = policyController.infer({
            frameKey: `${this.policyEpisode}:${controlFrame}`,
            robot: { ...this.robot },
            robotRadius: this.getCurrentRobotSpec().radius,
            goal: { ...this.goal },
            obstacles: this.obstacles.map((obstacle) => ({ ...obstacle })),
            graphObstacleBudget: this.config.policy?.graphObstacleBudget ?? 20
        });
        const nearestObstacleDistance = this.obstacles.length > 0
            ? Math.min(...this.obstacles.map((obstacle) => (
                distance(obstacle, this.robot) - obstacle.radius - this.getCurrentRobotSpec().radius
            )))
            : null;

        if (this.method === PLAYGROUND_METHODS.RL) {
            return {
                nominal: {
                    uRef: [...result.worldVelocity],
                    distance: distance(this.robot, this.goal)
                },
                solve: {
                    u: [...result.executedAction],
                    rawPolicyControl: [...result.policyMean],
                    status: 'solved',
                    feasible: true,
                    minMargin: null,
                    activeSet: [],
                    slack: 0,
                    slacks: [],
                    solveMs: result.inferenceMs ?? (getTimestampMs() - startedAt)
                },
                uRef: [...result.worldVelocity],
                controllerMode: 'rl-ppo-gnn',
                constrainedObstacles: [],
                overlayObstacles: [],
                overlays: [],
                policy: {
                    status: 'ready',
                    architecture: 'PPO-GNN',
                    historyLength: result.historyLength,
                    obstacleSlots: result.obstacleSlots,
                    activeObstacleCount: result.activeObstacleCount,
                    selectedObstacleIds: [...result.selectedObstacleIds],
                    omittedObstacleIds: [...result.omittedObstacleIds],
                    graphObstacleCount: result.graph?.obstacleIds?.length ?? 0,
                    graphNodeCount: result.graph?.currentNodes?.length ?? 0,
                    graphDirectedEdgeCount: result.graph?.currentDirectedEdgeCount ?? 0,
                    checkpoint: result.checkpoint,
                    checkpointStep: result.checkpointStep
                },
                graph: result.graph,
                qp: null,
                nearestObstacleDistance,
                minBarrier: null
            };
        }

        const selectedIds = new Set(result.qp?.selectedObstacleIds ?? []);
        const constrainedObstacles = this.obstacles.filter((obstacle) => selectedIds.has(obstacle.id));
        const slacks = result.qp?.slacks ?? [];
        const slackMax = slacks.length ? Math.max(...slacks) : 0;
        const diagnostics = result.qp?.diagnostics ?? {};
        return {
            nominal: {
                uRef: [...result.nominalWorldVelocity],
                body: [...result.nominalBodyVelocity],
                distance: distance(this.robot, this.goal)
            },
            solve: {
                u: [...result.executedAction],
                rawPolicyControl: [...result.rawPolicyControl],
                filteredWorldVelocity: [...result.filteredWorldVelocity],
                status: diagnostics.status ?? 'solved',
                feasible: diagnostics.feasible ?? true,
                minMargin: diagnostics.maximumConstraintViolation == null
                    ? null
                    : -diagnostics.maximumConstraintViolation,
                activeSet: [...selectedIds],
                slack: slackMax,
                slacks: [...slacks],
                solveMs: result.inferenceMs ?? (getTimestampMs() - startedAt)
            },
            uRef: [...result.nominalWorldVelocity],
            controllerMode: 'rl-diff-cvar',
            constrainedObstacles,
            overlayObstacles: constrainedObstacles,
            overlays: [],
            graph: result.graph,
            policy: {
                status: 'ready',
                graphObstacleCount: result.graph?.obstacleIds?.length ?? 0,
                graphNodeCount: result.graph?.currentNodes?.length ?? 0,
                graphDirectedEdgeCount: result.graph?.currentDirectedEdgeCount ?? 0,
                betaById: result.betaById,
                betaRange: result.betaRange,
                rSafeById: result.rSafeById
            },
            qp: result.qp,
            nearestObstacleDistance,
            minBarrier: result.qp?.selectedObstacles?.length
                ? Math.min(...result.qp.selectedObstacles.map((obstacle) => obstacle.barrier))
                : null
        };
    }

    evaluateController() {
        const startedAt = getTimestampMs();
        if (this.isCurrentPolicyLoading()) {
            return this.createPolicyLoadingSnapshot();
        }
        if (this.getCurrentPolicyController()) {
            try {
                return this.evaluatePolicyController(startedAt);
            } catch (error) {
                console.error('[policy inference]', error);
                this.policyControllers[this.method][this.robotModel] = null;
                this.policyStates[this.method][this.robotModel] = {
                    status: 'error',
                    message: error instanceof Error ? error.message : String(error)
                };
            }
        }
        const snapshot = this.evaluateNominalController(startedAt);
        snapshot.policy = { ...this.getCurrentPolicyState() };
        snapshot.controllerMode = 'nominal-fallback';
        return snapshot;
    }

    applyControl(control) {
        const dt = this.config.world.dt;
        const robotSpec = this.getCurrentRobotSpec();
        if (this.robotModel === ROBOT_MODELS.UNICYCLE) {
            const speed = clamp(control[0], -robotSpec.vMax, robotSpec.vMax);
            const turnRate = clamp(control[1], -robotSpec.omegaMax, robotSpec.omegaMax);
            const previousTheta = this.robot.theta;
            this.robot.x += speed * Math.cos(previousTheta) * dt;
            this.robot.y += speed * Math.sin(previousTheta) * dt;
            this.robot.theta = angleNormalize(previousTheta + turnRate * dt);
            this.robot.v = speed;
            this.robot.vx = speed * Math.cos(this.robot.theta);
            this.robot.vy = speed * Math.sin(this.robot.theta);
            return;
        }

        const velocity = clampMagnitude(control, robotSpec.vMax);
        this.robot.vx = velocity[0];
        this.robot.vy = velocity[1];
        this.robot.x += this.robot.vx * dt;
        this.robot.y += this.robot.vy * dt;
        this.robot.v = Math.hypot(this.robot.vx, this.robot.vy);
        this.robot.theta = 0;
    }

    triggerFailure(reason) {
        this.failure = {
            reason,
            details: 'Click anywhere to restart.'
        };
        this.paused = true;
        this.lastStatus = reason === 'collision' ? 'collision' : 'stopped';
    }

    refreshDiagnostics() {
        this.controllerSnapshot = this.evaluateController();
    }

    step() {
        if (this.paused || this.failure) {
            return;
        }

        // Evaluate from one synchronous scene, transition the robot and
        // obstacles, then append the next complete GNN history frame.
        this.controllerSnapshot = this.evaluateController();
        if (this.controllerSnapshot.controllerMode === 'policy-loading') {
            this.lastStatus = 'loading';
            return;
        }
        this.applyControl(this.controllerSnapshot.solve.u);
        this.stepObstacles();
        this.time += this.config.world.dt;
        this.policyFrame += 1;
        this.pushTrailPoint();
        this.controllerSnapshot = this.evaluateController();

        if (distance(this.robot, this.goal) < this.getReachThreshold()) {
            this.triggerSuccess();
            return;
        }

        if (this.checkCollision()) {
            this.triggerFailure('collision');
            return;
        }

        this.lastStatus = 'running';
    }

    getSnapshot() {
        const diffCvarActive = this.controllerSnapshot.controllerMode === 'rl-diff-cvar';
        return {
            method: this.method,
            robotModel: this.robotModel,
            robotSpec: this.getCurrentRobotSpec(),
            goal: this.goal,
            robot: this.robot,
            obstacles: this.obstacles,
            trail: this.trail,
            paused: this.paused,
            failure: this.failure,
            time: this.time,
            status: this.lastStatus,
            slackEnabled: diffCvarActive,
            controllerMode: this.controllerSnapshot.controllerMode,
            controller: this.controllerSnapshot,
            policyState: { ...this.getCurrentPolicyState() },
            obstacleSpeedCap: this.obstacleSpeedCap,
            randomObstacleCount: this.randomObstacleCount,
            controlParams: { ...this.getCurrentControlParams() },
            goalReachThreshold: this.getReachThreshold()
        };
    }
}
