import { buildSpatioTemporalGraph, SpatioTemporalHistory } from './spatioTemporalGraph.js';
import { PolicyWeights } from './weights.js';

function relu(value) {
    return value > 0 ? value : 0;
}
function sigmoid(value) {
    if (value >= 0) {
        const exponential = Math.exp(-value);
        return 1 / (1 + exponential);
    }
    const exponential = Math.exp(value);
    return exponential / (1 + exponential);
}

function activate(value, name) {
    if (name === 'relu') {
        return relu(value);
    }
    if (name === 'tanh') {
        return Math.tanh(value);
    }
    if (name === 'silu') {
        return value * sigmoid(value);
    }
    throw new Error(`Unsupported actor activation: ${name}`);
}

function nowMs() {
    return globalThis.performance?.now?.() ?? Date.now();
}

function makeLinear(weights, prefix) {
    const weight = weights.getTensor(`${prefix}.weight`);
    const bias = weights.getTensor(`${prefix}.bias`);
    if (weight.shape.length !== 2 || bias.shape.length !== 1 || weight.shape[0] !== bias.shape[0]) {
        throw new Error(`Invalid dense layer tensors at ${prefix}.`);
    }
    return Object.freeze({
        inputSize: weight.shape[1],
        outputSize: weight.shape[0],
        weight: weight.data,
        bias: bias.data
    });
}

function applyLinear(layer, input, output = new Float32Array(layer.outputSize), activation = null) {
    if (input.length !== layer.inputSize) {
        throw new Error(`Dense layer expected ${layer.inputSize} inputs; received ${input.length}.`);
    }
    const { weight, bias, inputSize, outputSize } = layer;
    for (let row = 0; row < outputSize; row += 1) {
        let sum = bias[row];
        const weightOffset = row * inputSize;
        for (let column = 0; column < inputSize; column += 1) {
            sum += weight[weightOffset + column] * input[column];
        }
        output[row] = activation ? activate(sum, activation) : sum;
    }
    return output;
}

function makeTwoLayerMlp(weights, prefix) {
    return Object.freeze([
        makeLinear(weights, `${prefix}.0`),
        makeLinear(weights, `${prefix}.1`)
    ]);
}

function applyTwoLayerMlp(layers, input, activationName, hiddenScratch = null, output = null) {
    const hidden = hiddenScratch ?? new Float32Array(layers[0].outputSize);
    applyLinear(layers[0], input, hidden, activationName);
    return applyLinear(
        layers[1],
        hidden,
        output ?? new Float32Array(layers[1].outputSize)
    );
}

function makeAttentionLayer(weights, index) {
    const prefix = `actor.graph_encoder.layers.${index}`;
    return Object.freeze({
        psi1: makeTwoLayerMlp(weights, `${prefix}.psi1`),
        psi2: makeTwoLayerMlp(weights, `${prefix}.psi2`),
        psi3: makeTwoLayerMlp(weights, `${prefix}.psi3`)
    });
}

function applyAttentionLayer(layer, inputNodes, graph, inputDimension) {
    const { edgeCount, nodeCount, receivers, senders, edgeFeatures, nodeMask } = graph;
    const pairDimension = inputDimension * 2 + 6;
    if (layer.psi1[0].inputSize !== pairDimension) {
        throw new Error(
            `Attention layer expected pair dimension ${layer.psi1[0].inputSize}; graph provides ${pairDimension}.`
        );
    }
    const latentDimension = layer.psi1[1].outputSize;
    const pair = new Float32Array(pairDimension);
    const psi1Hidden = new Float32Array(layer.psi1[0].outputSize);
    const edgeLatent = new Float32Array(latentDimension);
    const psi2Hidden = new Float32Array(layer.psi2[0].outputSize);
    const scoreOutput = new Float32Array(1);
    const psi3Hidden = new Float32Array(layer.psi3[0].outputSize);
    const message = new Float32Array(latentDimension);
    const messages = new Float32Array(edgeCount * latentDimension);
    const scores = new Float32Array(edgeCount);
    const edgeValid = new Uint8Array(edgeCount);
    const maxPerReceiver = new Float32Array(nodeCount);
    maxPerReceiver.fill(-1e9);

    for (let edgeIndex = 0; edgeIndex < edgeCount; edgeIndex += 1) {
        const receiver = receivers[edgeIndex];
        const sender = senders[edgeIndex];
        if (!nodeMask[receiver] || !nodeMask[sender]) {
            continue;
        }
        edgeValid[edgeIndex] = 1;
        const receiverOffset = receiver * inputDimension;
        const senderOffset = sender * inputDimension;
        for (let dimension = 0; dimension < inputDimension; dimension += 1) {
            pair[dimension] = inputNodes[receiverOffset + dimension];
            pair[inputDimension + dimension] = inputNodes[senderOffset + dimension];
        }
        const featureOffset = edgeIndex * 6;
        for (let dimension = 0; dimension < 6; dimension += 1) {
            pair[inputDimension * 2 + dimension] = edgeFeatures[featureOffset + dimension];
        }

        applyTwoLayerMlp(layer.psi1, pair, 'relu', psi1Hidden, edgeLatent);
        applyTwoLayerMlp(layer.psi2, edgeLatent, 'relu', psi2Hidden, scoreOutput);
        applyTwoLayerMlp(layer.psi3, edgeLatent, 'relu', psi3Hidden, message);
        const score = scoreOutput[0];
        scores[edgeIndex] = score;
        if (score > maxPerReceiver[receiver]) {
            maxPerReceiver[receiver] = score;
        }
        messages.set(message, edgeIndex * latentDimension);
    }

    const exponentials = new Float32Array(edgeCount);
    const sumPerReceiver = new Float32Array(nodeCount);
    for (let edgeIndex = 0; edgeIndex < edgeCount; edgeIndex += 1) {
        if (!edgeValid[edgeIndex]) {
            continue;
        }
        const receiver = receivers[edgeIndex];
        const exponential = Math.exp(scores[edgeIndex] - maxPerReceiver[receiver]);
        exponentials[edgeIndex] = exponential;
        sumPerReceiver[receiver] = sumPerReceiver[receiver] + exponential;
    }

    const outputNodes = new Float32Array(nodeCount * latentDimension);
    for (let edgeIndex = 0; edgeIndex < edgeCount; edgeIndex += 1) {
        if (!edgeValid[edgeIndex]) {
            continue;
        }
        const receiver = receivers[edgeIndex];
        const denominator = Math.max(sumPerReceiver[receiver], 1e-12);
        const attentionWeight = exponentials[edgeIndex] / denominator;
        const outputOffset = receiver * latentDimension;
        const messageOffset = edgeIndex * latentDimension;
        for (let dimension = 0; dimension < latentDimension; dimension += 1) {
            outputNodes[outputOffset + dimension] += (
                attentionWeight * messages[messageOffset + dimension]
            );
        }
    }
    return outputNodes;
}

function copyNodeLatent(nodes, nodeIndex, dimension) {
    return nodes.slice(nodeIndex * dimension, (nodeIndex + 1) * dimension);
}

function tensorOrConfig(weights, tensorName, configName) {
    if (weights.hasTensor(tensorName)) {
        return Array.from(weights.getTensor(tensorName).data);
    }
    return Array.from(weights.config[configName] ?? []);
}

/**
 * Forward-only browser implementation of the trained spatio-temporal GNN actor.
 * This class deliberately excludes the critic, stochastic log standard deviation,
 * PPO training state, and the downstream Diff-CVaR QP.
 */
export class GnnActorPolicy {
    constructor(
        weights,
        {
            maxObstacles = weights?.config?.trainedObstacleSlots ?? 20
        } = {}
    ) {
        if (!(weights instanceof PolicyWeights)) {
            throw new TypeError('GnnActorPolicy requires a PolicyWeights instance.');
        }
        this.weights = weights;
        this.config = Object.freeze({
            historyLen: Number(weights.config.historyLen ?? 3),
            graphLayers: Number(weights.config.graphLayers ?? 3),
            graphLatentDim: Number(weights.config.graphLatentDim ?? 16),
            positionScale: Number(weights.config.positionScale ?? 20),
            velocityScale: Number(weights.config.velocityScale ?? 1.5),
            actorActivation: String(weights.config.actorActivation ?? 'relu'),
            betaMin: Number(weights.config.betaMin ?? 0.05),
            betaBudget: Number(weights.config.betaBudget),
            qpTopK: Number(weights.config.qpTopK),
            marginBase: Number(weights.config.marginBase),
            marginExtraMax: Number(weights.config.marginExtraMax)
        });
        this.maxObstacles = maxObstacles;
        this.attentionLayers = Array.from(
            { length: this.config.graphLayers },
            (_, index) => makeAttentionLayer(weights, index)
        );
        this.robotFc = makeLinear(weights, 'actor.fc1');
        this.nominalHead = makeTwoLayerMlp(weights, 'actor.nominal_head');
        this.humanFc = makeLinear(weights, 'actor.human_fc1');
        this.betaHead = makeLinear(weights, 'actor.human_beta_head');
        this.safeRadiusHead = makeLinear(weights, 'actor.human_rsafe_head');
        this.actionLow = Object.freeze(tensorOrConfig(weights, 'action_low', 'actionLow'));
        this.actionHigh = Object.freeze(tensorOrConfig(weights, 'action_high', 'actionHigh'));
        this.gmmWeights = Object.freeze(tensorOrConfig(weights, 'actor.gmm_weights', 'gmmWeights'));
        this.gmmVariances = Object.freeze(tensorOrConfig(weights, 'actor.gmm_variances', 'gmmVariances'));
    }

    createHistory() {
        return new SpatioTemporalHistory({ historyLength: this.config.historyLen });
    }

    createGraph(history, { maxObstacles = this.maxObstacles } = {}) {
        return buildSpatioTemporalGraph(history, {
            historyLength: this.config.historyLen,
            maxObstacles,
            positionScale: this.config.positionScale,
            velocityScale: this.config.velocityScale
        });
    }

    encodeGraph(graph) {
        let nodes = graph.nodeFeatures;
        let nodeDimension = 3;
        for (const layer of this.attentionLayers) {
            nodes = applyAttentionLayer(layer, nodes, graph, nodeDimension);
            nodeDimension = layer.psi1[1].outputSize;
        }
        return { nodes, nodeDimension };
    }

    infer(historyOrGraph, options = {}) {
        const startedAt = nowMs();
        const graph = historyOrGraph?.nodeFeatures
            ? historyOrGraph
            : this.createGraph(historyOrGraph, options);
        const { nodes, nodeDimension } = this.encodeGraph(graph);
        const currentOffset = (graph.historyLength - 1) * graph.entityCount;
        const robotLatent = copyNodeLatent(nodes, currentOffset, nodeDimension);
        const robotHidden = applyLinear(
            this.robotFc,
            robotLatent,
            undefined,
            this.config.actorActivation
        );
        const nominalBodyVelocity = applyTwoLayerMlp(
            this.nominalHead,
            robotHidden,
            this.config.actorActivation
        );
        const cosine = Math.cos(graph.currentRobot.theta);
        const sine = Math.sin(graph.currentRobot.theta);
        const nominalWorldVelocity = new Float32Array([
            cosine * nominalBodyVelocity[0] - sine * nominalBodyVelocity[1],
            sine * nominalBodyVelocity[0] + cosine * nominalBodyVelocity[1]
        ]);

        const obstacleCount = graph.selectedObstacleIds.length;
        const beta = new Float32Array(obstacleCount);
        beta.fill(this.config.betaMin);
        const betaLogits = new Float32Array(obstacleCount);
        const rSafe = new Float32Array(obstacleCount);
        const marginLogits = new Float32Array(obstacleCount);
        const humanHidden = new Float32Array(this.humanFc.outputSize);
        const scalar = new Float32Array(1);
        const learnedObstacles = [];
        for (let obstacleIndex = 0; obstacleIndex < obstacleCount; obstacleIndex += 1) {
            const latent = copyNodeLatent(
                nodes,
                currentOffset + 1 + obstacleIndex,
                nodeDimension
            );
            applyLinear(
                this.humanFc,
                latent,
                humanHidden,
                this.config.actorActivation
            );
            applyLinear(this.betaHead, humanHidden, scalar);
            betaLogits[obstacleIndex] = scalar[0];
            applyLinear(this.safeRadiusHead, humanHidden, scalar);
            marginLogits[obstacleIndex] = scalar[0];
            const obstacle = graph.selectedObstacles[obstacleIndex];
            rSafe[obstacleIndex] = (
                graph.currentRobot.radius
                + obstacle.radius
                + this.config.marginBase
                + this.config.marginExtraMax * sigmoid(scalar[0])
            );
        }

        const qpObstacleCount = Math.min(this.config.qpTopK, obstacleCount);
        if (qpObstacleCount > 0) {
            let maximumLogit = -Infinity;
            for (let index = 0; index < qpObstacleCount; index += 1) {
                maximumLogit = Math.max(maximumLogit, betaLogits[index]);
            }
            const weights = new Float64Array(qpObstacleCount);
            let weightSum = 0;
            for (let index = 0; index < qpObstacleCount; index += 1) {
                weights[index] = Math.exp(betaLogits[index] - maximumLogit);
                weightSum += weights[index];
            }
            const remainingBudget = Math.max(
                this.config.betaBudget - this.config.betaMin * qpObstacleCount,
                0
            );
            for (let index = 0; index < qpObstacleCount; index += 1) {
                beta[index] = this.config.betaMin
                    + remainingBudget * weights[index] / Math.max(weightSum, 1e-8);
            }
        }

        for (let obstacleIndex = 0; obstacleIndex < obstacleCount; obstacleIndex += 1) {
            learnedObstacles.push({
                ...graph.selectedObstacles[obstacleIndex],
                beta: beta[obstacleIndex],
                rSafe: rSafe[obstacleIndex],
                marginLogit: marginLogits[obstacleIndex]
            });
        }

        return {
            nominalBodyVelocity,
            nominalWorldVelocity,
            beta,
            betaLogits,
            betaRange: {
                min: this.config.betaMin,
                max: qpObstacleCount > 0
                    ? this.config.betaBudget - this.config.betaMin * (qpObstacleCount - 1)
                    : this.config.betaBudget
            },
            rSafe,
            marginLogits,
            obstacleIds: [...graph.selectedObstacleIds],
            selectedObstacleIds: [...graph.selectedObstacleIds],
            omittedObstacleIds: [...graph.omittedObstacleIds],
            learnedObstacles,
            betaById: new Map(graph.selectedObstacleIds.map((id, index) => [id, beta[index]])),
            rSafeById: new Map(graph.selectedObstacleIds.map((id, index) => [id, rSafe[index]])),
            robotLatent,
            graph,
            graphVisualization: graph.visualization,
            inferenceMs: nowMs() - startedAt
        };
    }
}

/** Forward-only deterministic PPO-GNN actor without a safety filter. */
export class PpoGnnActorPolicy {
    constructor(
        weights,
        {
            maxObstacles = weights?.config?.trainedObstacleSlots ?? 20
        } = {}
    ) {
        if (!(weights instanceof PolicyWeights)) {
            throw new TypeError('PpoGnnActorPolicy requires a PolicyWeights instance.');
        }
        if (weights.config.modelType !== 'ppo_gnn') {
            throw new Error(`PpoGnnActorPolicy cannot load ${weights.config.modelType}.`);
        }
        this.weights = weights;
        this.config = Object.freeze({
            historyLen: Number(weights.config.historyLen ?? 3),
            graphLayers: Number(weights.config.graphLayers ?? 3),
            graphLatentDim: Number(weights.config.graphLatentDim ?? 16),
            positionScale: Number(weights.config.positionScale ?? 20),
            velocityScale: Number(weights.config.velocityScale ?? 1.5),
            actorActivation: String(weights.config.actorActivation ?? 'relu')
        });
        this.maxObstacles = maxObstacles;
        this.attentionLayers = Array.from(
            { length: this.config.graphLayers },
            (_, index) => makeAttentionLayer(weights, index)
        );
        this.robotFc = makeLinear(weights, 'actor.fc1');
        this.controlHead = makeTwoLayerMlp(weights, 'actor.control_head');
        this.actionLow = Object.freeze(tensorOrConfig(weights, 'action_low', 'actionLow'));
        this.actionHigh = Object.freeze(tensorOrConfig(weights, 'action_high', 'actionHigh'));
    }

    createHistory() {
        return new SpatioTemporalHistory({ historyLength: this.config.historyLen });
    }

    createGraph(history, { maxObstacles = this.maxObstacles } = {}) {
        return buildSpatioTemporalGraph(history, {
            historyLength: this.config.historyLen,
            maxObstacles,
            positionScale: this.config.positionScale,
            velocityScale: this.config.velocityScale
        });
    }

    encodeGraph(graph) {
        let nodes = graph.nodeFeatures;
        let nodeDimension = 3;
        for (const layer of this.attentionLayers) {
            nodes = applyAttentionLayer(layer, nodes, graph, nodeDimension);
            nodeDimension = layer.psi1[1].outputSize;
        }
        return { nodes, nodeDimension };
    }

    infer(historyOrGraph, options = {}) {
        const startedAt = nowMs();
        const graph = historyOrGraph?.nodeFeatures
            ? historyOrGraph
            : this.createGraph(historyOrGraph, options);
        const { nodes, nodeDimension } = this.encodeGraph(graph);
        const currentOffset = (graph.historyLength - 1) * graph.entityCount;
        const robotLatent = copyNodeLatent(nodes, currentOffset, nodeDimension);
        const robotHidden = applyLinear(
            this.robotFc,
            robotLatent,
            undefined,
            this.config.actorActivation
        );
        const policyMean = applyTwoLayerMlp(
            this.controlHead,
            robotHidden,
            this.config.actorActivation
        );
        const action = new Float32Array(policyMean.length);
        for (let index = 0; index < policyMean.length; index += 1) {
            const scale = 0.5 * (this.actionHigh[index] - this.actionLow[index]);
            const bias = 0.5 * (this.actionHigh[index] + this.actionLow[index]);
            action[index] = bias + scale * Math.tanh(policyMean[index]);
        }
        return {
            action,
            policyMean,
            robotLatent,
            graph,
            graphVisualization: graph.visualization,
            selectedObstacleIds: [...graph.selectedObstacleIds],
            omittedObstacleIds: [...graph.omittedObstacleIds],
            inferenceMs: nowMs() - startedAt
        };
    }
}
