import {
    solveDiffCvarSingleIntegrator,
    solveDiffCvarUnicycle
} from './diffCvarQp.js';
import { GnnActorPolicy, PpoGnnActorPolicy } from './gnnActor.js';
import { loadPolicyWeights } from './weights.js';

function nowMs() {
    return globalThis.performance?.now?.() ?? Date.now();
}

function mapToObject(map) {
    return Object.fromEntries(map.entries());
}

function qpConfigFromManifest(config) {
    return {
        topK: Number(config.qpTopK ?? 5),
        alpha: Number(config.alpha ?? 2),
        lookaheadDistance: Number(config.lookaheadDistance ?? 0.2),
        gmmLateralRatio: Number(config.gmmLateralRatio ?? 0.3),
        gmmWeights: Array.from(config.gmmWeights ?? [0.6, 0.2, 0.2]),
        gmmVariances: Array.from(config.gmmVariances ?? [0.01, 0.04, 0.04]),
        slackWeight: Number(config.qpSlackWeight ?? 10),
        actionLow: Array.from(config.actionLow ?? [-1.5, -1.57]),
        actionHigh: Array.from(config.actionHigh ?? [1.5, 1.57]),
        qpMaxIterations: Number(config.qpMaxIterations ?? 40),
        qpEpsilon: Number(config.qpEpsilon ?? 1e-12),
        qpNotImprovedLimit: Number(config.qpNotImprovedLimit ?? 3)
    };
}

const POLICY_SOLVERS = Object.freeze({
    single_integrator: solveDiffCvarSingleIntegrator,
    unicycle: solveDiffCvarUnicycle
});

export class CrowdNavPolicyRuntime {
    constructor(weights, { graphObstacleBudget } = {}) {
        this.weights = weights;
        this.robotType = String(weights.config.robotType);
        this.method = 'diff_cvar_rl';
        this.solvePolicyQp = POLICY_SOLVERS[this.robotType];
        if (!this.solvePolicyQp) {
            throw new Error(`Unsupported policy robot type: ${this.robotType}`);
        }
        this.actor = new GnnActorPolicy(weights, {
            maxObstacles: graphObstacleBudget ?? weights.config.trainedObstacleSlots ?? 20
        });
        this.graphObstacleBudget = graphObstacleBudget
            ?? weights.config.trainedObstacleSlots
            ?? 20;
        this.qpConfig = qpConfigFromManifest(weights.config);
        this.history = this.actor.createHistory();
        this.lastFrameKey = null;
        this.lastResult = null;
    }

    reset() {
        this.history.reset();
        this.lastFrameKey = null;
        this.lastResult = null;
    }

    infer(scene) {
        if (scene.frameKey === this.lastFrameKey && this.lastResult) {
            return this.lastResult;
        }
        const startedAt = nowMs();
        const policyScene = {
            robot: {
                ...scene.robot,
                theta: this.robotType === 'single_integrator' ? 0 : scene.robot.theta,
                radius: scene.robotRadius ?? scene.robot.radius ?? 0.3
            },
            goal: scene.goal,
            obstacles: scene.obstacles
        };
        this.history.push(policyScene);
        const actor = this.actor.infer(this.history, {
            maxObstacles: scene.graphObstacleBudget ?? this.graphObstacleBudget
        });
        const qp = this.solvePolicyQp({
            robot: policyScene.robot,
            nominalWorldVelocity: actor.nominalWorldVelocity,
            obstacles: actor.learnedObstacles,
            beta: actor.betaById,
            rSafe: actor.rSafeById,
            config: this.qpConfig
        });
        const graphNodes = actor.graphVisualization.nodes;
        const graphEdges = actor.graphVisualization.edges;
        const graph = {
            obstacleIds: [...actor.obstacleIds],
            omittedObstacleIds: [...actor.omittedObstacleIds],
            currentNodes: graphNodes,
            currentEdges: graphEdges,
            currentDirectedEdgeCount: graphNodes.length * Math.max(0, graphNodes.length - 1),
            temporalNodeCount: actor.graph.nodeCount,
            temporalDirectedEdgeCount: actor.graph.edgeCount
        };
        const result = {
            robotType: this.robotType,
            nominalBodyVelocity: Array.from(actor.nominalBodyVelocity),
            nominalWorldVelocity: Array.from(actor.nominalWorldVelocity),
            betaById: mapToObject(actor.betaById),
            betaRange: { ...actor.betaRange },
            rSafeById: mapToObject(actor.rSafeById),
            rawPolicyControl: [...qp.rawPolicyControl],
            executedAction: [...qp.executedAction],
            filteredWorldVelocity: [...qp.diagnostics.lookaheadVelocity],
            graph,
            qp,
            actorInferenceMs: actor.inferenceMs,
            inferenceMs: nowMs() - startedAt
        };
        this.lastFrameKey = scene.frameKey;
        this.lastResult = result;
        return result;
    }
}

export class PpoGnnPolicyRuntime {
    constructor(weights, { graphObstacleBudget } = {}) {
        this.weights = weights;
        this.robotType = String(weights.config.robotType);
        this.method = 'ppo_gnn';
        this.checkpoint = String(weights.source.checkpoint ?? 'unknown');
        this.checkpointStep = Number(weights.source.checkpointStep);
        this.actor = new PpoGnnActorPolicy(weights, {
            maxObstacles: graphObstacleBudget ?? weights.config.trainedObstacleSlots
        });
        this.history = this.actor.createHistory();
        this.lastFrameKey = null;
        this.lastResult = null;
    }

    reset() {
        this.history.reset();
        this.lastFrameKey = null;
        this.lastResult = null;
    }

    infer(scene) {
        if (scene.frameKey === this.lastFrameKey && this.lastResult) {
            return this.lastResult;
        }
        const startedAt = nowMs();
        const policyScene = {
            robot: {
                ...scene.robot,
                theta: this.robotType === 'single_integrator' ? 0 : scene.robot.theta,
                radius: scene.robotRadius ?? scene.robot.radius ?? 0.3
            },
            goal: scene.goal,
            obstacles: scene.obstacles
        };
        this.history.push(policyScene);
        const actor = this.actor.infer(this.history);
        const action = Array.from(actor.action);
        const theta = policyScene.robot.theta;
        const worldVelocity = this.robotType === 'unicycle'
            ? [action[0] * Math.cos(theta), action[0] * Math.sin(theta)]
            : [...action];
        const graphNodes = actor.graphVisualization.nodes;
        const graphEdges = actor.graphVisualization.edges;
        const graph = {
            obstacleIds: [...actor.selectedObstacleIds],
            omittedObstacleIds: [...actor.omittedObstacleIds],
            currentNodes: graphNodes,
            currentEdges: graphEdges,
            currentDirectedEdgeCount: graphNodes.length * Math.max(0, graphNodes.length - 1),
            temporalNodeCount: actor.graph.nodeCount,
            temporalDirectedEdgeCount: actor.graph.edgeCount
        };
        const result = {
            method: this.method,
            robotType: this.robotType,
            policyMean: Array.from(actor.policyMean),
            executedAction: action,
            worldVelocity,
            selectedObstacleIds: [...actor.selectedObstacleIds],
            omittedObstacleIds: [...actor.omittedObstacleIds],
            activeObstacleCount: actor.selectedObstacleIds.length,
            historyLength: this.actor.config.historyLen,
            obstacleSlots: this.actor.maxObstacles,
            graph,
            checkpoint: this.checkpoint,
            checkpointStep: this.checkpointStep,
            actorInferenceMs: actor.inferenceMs,
            inferenceMs: nowMs() - startedAt
        };
        this.lastFrameKey = scene.frameKey;
        this.lastResult = result;
        return result;
    }
}

export async function loadCrowdNavPolicyRuntime(
    manifestUrl,
    {
        graphObstacleBudget,
        verifyHash = true,
        fetchImpl,
        signal
    } = {}
) {
    const weights = await loadPolicyWeights(manifestUrl, {
        verifyHash,
        fetchImpl,
        signal
    });
    return new CrowdNavPolicyRuntime(weights, { graphObstacleBudget });
}

export async function loadPolicyRuntime(
    manifestUrl,
    {
        graphObstacleBudget,
        verifyHash = true,
        fetchImpl,
        signal
    } = {}
) {
    const weights = await loadPolicyWeights(manifestUrl, {
        verifyHash,
        fetchImpl,
        signal
    });
    if (weights.config.modelType === 'diff_cvar_gnn') {
        return new CrowdNavPolicyRuntime(weights, { graphObstacleBudget });
    }
    if (weights.config.modelType === 'ppo_gnn') {
        return new PpoGnnPolicyRuntime(weights, { graphObstacleBudget });
    }
    throw new Error(`Unsupported browser policy model type: ${weights.config.modelType}`);
}
