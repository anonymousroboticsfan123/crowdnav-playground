import { solveDenseInequalityQp } from './denseQp.js';

const SQRT_TWO_PI = Math.sqrt(2 * Math.PI);
const CVAR_BETA_EPSILON = 1e-6;
const VELOCITY_EPSILON = 1e-6;
const CVAR_VARIANCE_EPSILON = 1e-8;
const SMOOTH_MAX_TEMPERATURE = 0.1;

export const DEFAULT_DIFF_CVAR_QP_CONFIG = Object.freeze({
    topK: 5,
    alpha: 2,
    lookaheadDistance: 0.2,
    gmmLateralRatio: 0.3,
    gmmWeights: Object.freeze([0.6, 0.2, 0.2]),
    gmmVariances: Object.freeze([0.01, 0.04, 0.04]),
    slackWeight: 10,
    actionLow: Object.freeze([-1.5, -1.57]),
    actionHigh: Object.freeze([1.5, 1.57]),
    qpMaxIterations: 40,
    qpEpsilon: 1e-12,
    qpNotImprovedLimit: 3
});

function assertFiniteNumber(name, value) {
    if (!Number.isFinite(value)) {
        throw new TypeError(`${name} must be finite`);
    }
}

function assertPair(name, values) {
    if (values == null || values.length !== 2) {
        throw new RangeError(`${name} must contain exactly two values`);
    }
    assertFiniteNumber(`${name}[0]`, Number(values[0]));
    assertFiniteNumber(`${name}[1]`, Number(values[1]));
}

export function createDiffCvarQpConfig(overrides = {}) {
    const gmmVariances = overrides.gmmStds
        ? Array.from(overrides.gmmStds, (standardDeviation) => standardDeviation ** 2)
        : Array.from(overrides.gmmVariances ?? DEFAULT_DIFF_CVAR_QP_CONFIG.gmmVariances);
    const config = {
        ...DEFAULT_DIFF_CVAR_QP_CONFIG,
        ...overrides,
        gmmWeights: Array.from(overrides.gmmWeights ?? DEFAULT_DIFF_CVAR_QP_CONFIG.gmmWeights),
        gmmVariances,
        actionLow: Array.from(overrides.actionLow ?? DEFAULT_DIFF_CVAR_QP_CONFIG.actionLow),
        actionHigh: Array.from(overrides.actionHigh ?? DEFAULT_DIFF_CVAR_QP_CONFIG.actionHigh)
    };
    delete config.gmmStds;

    if (!Number.isInteger(config.topK) || config.topK <= 0) {
        throw new RangeError('topK must be a positive integer');
    }
    if (config.gmmWeights.length !== 3 || config.gmmVariances.length !== 3) {
        throw new RangeError('the reference Diff-CVaR predictor requires exactly three GMM components');
    }
    assertPair('actionLow', config.actionLow);
    assertPair('actionHigh', config.actionHigh);
    for (let index = 0; index < 2; index += 1) {
        if (config.actionLow[index] >= config.actionHigh[index]) {
            throw new RangeError(`actionLow[${index}] must be smaller than actionHigh[${index}]`);
        }
    }
    for (const [name, value] of [
        ['alpha', config.alpha],
        ['lookaheadDistance', config.lookaheadDistance],
        ['gmmLateralRatio', config.gmmLateralRatio],
        ['slackWeight', config.slackWeight],
        ['qpEpsilon', config.qpEpsilon]
    ]) {
        assertFiniteNumber(name, value);
    }
    if (config.lookaheadDistance <= 0 || config.slackWeight <= 0 || config.qpEpsilon <= 0) {
        throw new RangeError('lookaheadDistance, slackWeight, and qpEpsilon must be positive');
    }
    for (let index = 0; index < config.gmmVariances.length; index += 1) {
        if (!Number.isFinite(config.gmmVariances[index]) || config.gmmVariances[index] < 0) {
            throw new RangeError(`gmmVariances[${index}] must be finite and non-negative`);
        }
    }
    return config;
}

function isActiveObstacle(obstacle) {
    return obstacle != null
        && obstacle.active !== false
        && Number.isFinite(obstacle.x)
        && Number.isFinite(obstacle.y);
}

/**
 * Rank active obstacles by Euclidean center distance, matching
 * `_select_qp_topk` in the JAX policy. Ties preserve environment array order.
 */
export function selectNearestQpObstacles(robot, obstacles, topK = 5) {
    assertFiniteNumber('robot.x', robot?.x);
    assertFiniteNumber('robot.y', robot?.y);
    if (!Array.isArray(obstacles)) {
        throw new TypeError('obstacles must be an array');
    }
    if (!Number.isInteger(topK) || topK <= 0) {
        throw new RangeError('topK must be a positive integer');
    }
    return obstacles
        .map((obstacle, index) => ({
            obstacle,
            index,
            distance: isActiveObstacle(obstacle)
                ? Math.hypot(robot.x - obstacle.x, robot.y - obstacle.y)
                : Infinity
        }))
        .filter((candidate) => Number.isFinite(candidate.distance))
        .sort((left, right) => left.distance - right.distance || left.index - right.index)
        .slice(0, topK);
}

function lookupLearnedValue(values, obstacle, originalIndex, property) {
    let value;
    if (values instanceof Map) {
        value = values.get(obstacle.id);
    } else if (Array.isArray(values) || ArrayBuffer.isView(values)) {
        value = values[originalIndex];
    } else if (values && typeof values === 'object') {
        value = values[obstacle.id];
    }
    if (value == null) {
        value = obstacle[property];
    }
    if (!Number.isFinite(Number(value))) {
        throw new TypeError(
            `selected obstacle ${String(obstacle.id ?? originalIndex)} is missing learned ${property}`
        );
    }
    return Number(value);
}

// Peter J. Acklam's inverse-normal approximation. The beta range used by the
// trained model ([0.05, 0.5]) stays comfortably away from the extreme tails.
export function normalQuantile(probability) {
    if (!(probability > 0 && probability < 1)) {
        if (probability === 0) return -Infinity;
        if (probability === 1) return Infinity;
        return NaN;
    }
    const a = [
        -3.969683028665376e1,
        2.209460984245205e2,
        -2.759285104469687e2,
        1.38357751867269e2,
        -3.066479806614716e1,
        2.506628277459239
    ];
    const b = [
        -5.447609879822406e1,
        1.615858368580409e2,
        -1.556989798598866e2,
        6.680131188771972e1,
        -1.328068155288572e1
    ];
    const c = [
        -7.784894002430293e-3,
        -3.223964580411365e-1,
        -2.400758277161838,
        -2.549732539343734,
        4.374664141464968,
        2.938163982698783
    ];
    const d = [
        7.784695709041462e-3,
        3.224671290700398e-1,
        2.445134137142996,
        3.754408661907416
    ];
    const low = 0.02425;
    const high = 1 - low;
    if (probability < low) {
        const q = Math.sqrt(-2 * Math.log(probability));
        return (((((c[0] * q + c[1]) * q + c[2]) * q + c[3]) * q + c[4]) * q + c[5])
            / ((((d[0] * q + d[1]) * q + d[2]) * q + d[3]) * q + 1);
    }
    if (probability > high) {
        const q = Math.sqrt(-2 * Math.log(1 - probability));
        return -(((((c[0] * q + c[1]) * q + c[2]) * q + c[3]) * q + c[4]) * q + c[5])
            / ((((d[0] * q + d[1]) * q + d[2]) * q + d[3]) * q + 1);
    }
    const q = probability - 0.5;
    const r = q * q;
    return (((((a[0] * r + a[1]) * r + a[2]) * r + a[3]) * r + a[4]) * r + a[5]) * q
        / (((((b[0] * r + b[1]) * r + b[2]) * r + b[3]) * r + b[4]) * r + 1);
}

export function cvarCoefficient(beta) {
    const clippedBeta = Math.min(1 - CVAR_BETA_EPSILON, Math.max(CVAR_BETA_EPSILON, beta));
    const quantile = normalQuantile(1 - clippedBeta);
    const density = Math.exp(-0.5 * quantile * quantile) / SQRT_TWO_PI;
    return density / clippedBeta;
}

function logSumExp(values) {
    let maximum = -Infinity;
    for (const value of values) {
        maximum = Math.max(maximum, value);
    }
    let sum = 0;
    for (const value of values) {
        sum += Math.exp(value - maximum);
    }
    return maximum + Math.log(sum);
}

function velocityGmmMeans(vx, vy, lateralRatio) {
    const speed = Math.hypot(vx, vy);
    if (speed < VELOCITY_EPSILON) {
        return [[vx, vy], [vx, vy], [vx, vy]];
    }
    const directionX = vx / (speed + VELOCITY_EPSILON);
    const directionY = vy / (speed + VELOCITY_EPSILON);
    const lateral = lateralRatio * speed;
    let leftX = vx - lateral * directionY;
    let leftY = vy + lateral * directionX;
    let rightX = vx + lateral * directionY;
    let rightY = vy - lateral * directionX;
    const leftNorm = Math.hypot(leftX, leftY);
    const rightNorm = Math.hypot(rightX, rightY);
    if (leftNorm > VELOCITY_EPSILON) {
        const scale = speed / leftNorm;
        leftX *= scale;
        leftY *= scale;
    }
    if (rightNorm > VELOCITY_EPSILON) {
        const scale = speed / rightNorm;
        rightX *= scale;
        rightY *= scale;
    }
    return [[vx, vy], [leftX, leftY], [rightX, rightY]];
}

function buildSlots(robot, selected, betaValues, rSafeValues, topK) {
    const slots = [];
    for (let slotIndex = 0; slotIndex < topK; slotIndex += 1) {
        const candidate = selected[slotIndex];
        if (!candidate) {
            slots.push({
                active: false,
                id: null,
                originalIndex: -1,
                centerDistance: Infinity,
                relX: 0,
                relY: 0,
                vx: 0,
                vy: 0,
                radius: 0,
                beta: 0.5,
                rSafe: 0
            });
            continue;
        }
        const { obstacle, index, distance } = candidate;
        const beta = lookupLearnedValue(betaValues, obstacle, index, 'beta');
        const rSafe = lookupLearnedValue(rSafeValues, obstacle, index, 'rSafe');
        if (!(beta > 0 && beta < 1)) {
            throw new RangeError(`beta for ${String(obstacle.id ?? index)} must lie in (0, 1)`);
        }
        if (rSafe < 0) {
            throw new RangeError(`rSafe for ${String(obstacle.id ?? index)} must be non-negative`);
        }
        slots.push({
            active: true,
            id: obstacle.id ?? index,
            originalIndex: index,
            centerDistance: distance,
            relX: robot.x - obstacle.x,
            relY: robot.y - obstacle.y,
            vx: Number(obstacle.vx ?? 0),
            vy: Number(obstacle.vy ?? 0),
            radius: Number(obstacle.radius ?? 0),
            beta,
            rSafe
        });
    }
    return slots;
}

function singleIntegratorObjective(nominalWorldVelocity) {
    return {
        jacobian: [1, 0, 0, 1],
        q: [2, 0, 0, 2],
        p: [-2 * nominalWorldVelocity[0], -2 * nominalWorldVelocity[1]]
    };
}

function unicycleObjective(theta, lookaheadDistance, nominalWorldVelocity) {
    const cosine = Math.cos(theta);
    const sine = Math.sin(theta);
    const j00 = cosine;
    const j01 = -lookaheadDistance * sine;
    const j10 = sine;
    const j11 = lookaheadDistance * cosine;
    const q00 = 2 * (j00 * j00 + j10 * j10) + 1e-6;
    const q01 = 2 * (j00 * j01 + j10 * j11);
    const q11 = 2 * (j01 * j01 + j11 * j11) + 1e-6;
    const p0 = -2 * (j00 * nominalWorldVelocity[0] + j10 * nominalWorldVelocity[1]);
    const p1 = -2 * (j01 * nominalWorldVelocity[0] + j11 * nominalWorldVelocity[1]);
    return {
        jacobian: [j00, j01, j10, j11],
        q: [q00, q01, q01, q11],
        p: [p0, p1]
    };
}

function singleIntegratorCbfRows(slots, config) {
    const rows = [];
    for (const slot of slots) {
        if (!slot.active) {
            rows.push({
                g: [0, 0],
                h: 0,
                barrier: 0,
                rhsWorst: 0,
                cvarCoefficient: 0,
                lookaheadRelative: [0, 0],
                gmmMeans: [[0, 0], [0, 0], [0, 0]]
            });
            continue;
        }
        const relativeNormSquared = slot.relX * slot.relX + slot.relY * slot.relY;
        const barrier = relativeNormSquared - slot.rSafe * slot.rSafe;
        const means = velocityGmmMeans(slot.vx, slot.vy, config.gmmLateralRatio);
        const coefficient = cvarCoefficient(slot.beta);
        const componentRhs = means.map((mean, component) => {
            const sigma = Math.sqrt(
                4 * config.gmmVariances[component] * relativeNormSquared
                + CVAR_VARIANCE_EPSILON
            );
            const relativeDotMean = 2 * (
                mean[0] * slot.relX + mean[1] * slot.relY
            );
            return -config.alpha * barrier + relativeDotMean + sigma * coefficient;
        });
        const rhsWorst = SMOOTH_MAX_TEMPERATURE * logSumExp(
            componentRhs.map((value) => value / SMOOTH_MAX_TEMPERATURE)
        );
        rows.push({
            g: [-2 * slot.relX, -2 * slot.relY],
            h: -rhsWorst,
            barrier,
            rhsWorst,
            cvarCoefficient: coefficient,
            lookaheadRelative: [slot.relX, slot.relY],
            gmmMeans: means,
            componentRhs
        });
    }
    return rows;
}

function unicycleCbfRows(theta, slots, config) {
    const cosine = Math.cos(theta);
    const sine = Math.sin(theta);
    const rows = [];
    for (const slot of slots) {
        if (!slot.active) {
            rows.push({
                g: [0, 0],
                h: 0,
                barrier: 0,
                rhsWorst: 0,
                cvarCoefficient: 0,
                lookaheadRelative: [0, 0],
                gmmMeans: [[0, 0], [0, 0], [0, 0]]
            });
            continue;
        }
        const lookaheadX = slot.relX + config.lookaheadDistance * cosine;
        const lookaheadY = slot.relY + config.lookaheadDistance * sine;
        const lookaheadNormSquared = lookaheadX * lookaheadX + lookaheadY * lookaheadY;
        const augmentedSafeRadius = slot.rSafe + config.lookaheadDistance;
        const barrier = lookaheadNormSquared - augmentedSafeRadius * augmentedSafeRadius;
        const lgV = 2 * (lookaheadX * cosine + lookaheadY * sine);
        const lgOmega = 2 * config.lookaheadDistance
            * (lookaheadY * cosine - lookaheadX * sine);
        const means = velocityGmmMeans(slot.vx, slot.vy, config.gmmLateralRatio);
        const coefficient = cvarCoefficient(slot.beta);
        const componentRhs = means.map((mean, component) => {
            const sigma = Math.sqrt(
                4 * config.gmmVariances[component] * lookaheadNormSquared
                + CVAR_VARIANCE_EPSILON
            );
            const relativeDotMean = 2 * (
                mean[0] * lookaheadX + mean[1] * lookaheadY
            );
            return -config.alpha * barrier + relativeDotMean + sigma * coefficient;
        });
        const rhsWorst = SMOOTH_MAX_TEMPERATURE * logSumExp(
            componentRhs.map((value) => value / SMOOTH_MAX_TEMPERATURE)
        );
        rows.push({
            g: [-lgV, -lgOmega],
            h: -rhsWorst,
            barrier,
            rhsWorst,
            cvarCoefficient: coefficient,
            lookaheadRelative: [lookaheadX, lookaheadY],
            gmmMeans: means,
            componentRhs
        });
    }
    return rows;
}

function assembleSlackQp(objective, cbfRows, config) {
    const actionDimension = 2;
    const slackDimension = cbfRows.length;
    const variableCount = actionDimension + slackDimension;
    const inequalityCount = 2 * slackDimension + 2 * actionDimension;
    const q = new Float64Array(variableCount * variableCount);
    q[0] = objective.q[0];
    q[1] = objective.q[1];
    q[variableCount] = objective.q[2];
    q[variableCount + 1] = objective.q[3];
    for (let index = 0; index < slackDimension; index += 1) {
        q[(actionDimension + index) * variableCount + actionDimension + index]
            = 2 * config.slackWeight;
    }
    const p = new Float64Array(variableCount);
    p[0] = objective.p[0];
    p[1] = objective.p[1];
    const g = new Float64Array(inequalityCount * variableCount);
    const h = new Float64Array(inequalityCount);

    for (let index = 0; index < slackDimension; index += 1) {
        const cbfOffset = index * variableCount;
        g[cbfOffset] = cbfRows[index].g[0];
        g[cbfOffset + 1] = cbfRows[index].g[1];
        g[cbfOffset + actionDimension + index] = -1;
        h[index] = cbfRows[index].h;

        const slackRow = slackDimension + index;
        g[slackRow * variableCount + actionDimension + index] = -1;
    }

    const boundsStart = 2 * slackDimension;
    for (let action = 0; action < actionDimension; action += 1) {
        const upperRow = boundsStart + action;
        const lowerRow = boundsStart + actionDimension + action;
        g[upperRow * variableCount + action] = 1;
        h[upperRow] = config.actionHigh[action];
        g[lowerRow * variableCount + action] = -1;
        h[lowerRow] = -config.actionLow[action];
    }
    return { q, p, g, h, variableCount, inequalityCount };
}

function solveTwoByTwo(matrix, rightHandSide) {
    const determinant = matrix[0] * matrix[3] - matrix[1] * matrix[2];
    return [
        (rightHandSide[0] * matrix[3] - matrix[1] * rightHandSide[1]) / determinant,
        (matrix[0] * rightHandSide[1] - rightHandSide[0] * matrix[2]) / determinant
    ];
}

function multiplyJacobian(jacobian, control) {
    return [
        jacobian[0] * control[0] + jacobian[1] * control[1],
        jacobian[2] * control[0] + jacobian[3] * control[1]
    ];
}

export function policyActionToEnvironmentAction(
    policyAction,
    actionLow = DEFAULT_DIFF_CVAR_QP_CONFIG.actionLow,
    actionHigh = DEFAULT_DIFF_CVAR_QP_CONFIG.actionHigh
) {
    assertPair('policyAction', policyAction);
    assertPair('actionLow', actionLow);
    assertPair('actionHigh', actionHigh);
    const squashed = [Math.tanh(policyAction[0]), Math.tanh(policyAction[1])];
    const action = squashed.map((value, index) => {
        const scale = 0.5 * (actionHigh[index] - actionLow[index]);
        const bias = 0.5 * (actionHigh[index] + actionLow[index]);
        return bias + scale * value;
    });
    return { action, squashed };
}

function qpDiagnostics(qp, solver, solution, cbfRows, slots, objective, nominalWorldVelocity) {
    let maximumConstraintViolation = 0;
    for (let row = 0; row < qp.inequalityCount; row += 1) {
        let value = -qp.h[row];
        for (let column = 0; column < qp.variableCount; column += 1) {
            value += qp.g[row * qp.variableCount + column] * solution[column];
        }
        maximumConstraintViolation = Math.max(maximumConstraintViolation, value);
    }
    const rawControl = [solution[0], solution[1]];
    const lookaheadVelocity = multiplyJacobian(objective.jacobian, rawControl);
    const correctionNorm = Math.hypot(
        lookaheadVelocity[0] - nominalWorldVelocity[0],
        lookaheadVelocity[1] - nominalWorldVelocity[1]
    );
    const cbfResiduals = cbfRows.map((row, index) => {
        if (!slots[index].active) return 0;
        return row.g[0] * rawControl[0] + row.g[1] * rawControl[1] - row.h;
    });
    const finite = Array.from(solution).every(Number.isFinite);
    return {
        status: finite && maximumConstraintViolation <= 1e-6 ? 'solved' : 'inaccurate',
        feasible: finite && maximumConstraintViolation <= 1e-6,
        iterations: solver.iterations,
        stopReason: solver.stopReason,
        convergedToConfiguredEpsilon: solver.converged,
        bestResidual: solver.bestResidual,
        primalResidual: solver.primalResidual,
        dualResidual: solver.dualResidual,
        complementarity: solver.complementarity,
        maximumConstraintViolation,
        maximumCbfResidual: cbfResiduals.length ? Math.max(...cbfResiduals) : 0,
        cbfResiduals,
        correctionNorm,
        lookaheadVelocity
    };
}

function reducedSlackObjective(control, objective, cbfRows, slots, slackWeight) {
    const [u0, u1] = control;
    let value = 0.5 * (
        u0 * (objective.q[0] * u0 + objective.q[1] * u1)
        + u1 * (objective.q[2] * u0 + objective.q[3] * u1)
    ) + objective.p[0] * u0 + objective.p[1] * u1;
    for (let index = 0; index < cbfRows.length; index += 1) {
        if (!slots[index].active) {
            continue;
        }
        const row = cbfRows[index];
        const violation = Math.max(0, row.g[0] * u0 + row.g[1] * u1 - row.h);
        value += slackWeight * violation * violation;
    }
    return value;
}

function solveSlackQpActiveSet(objective, cbfRows, slots, config, variableCount) {
    const activeRows = cbfRows
        .map((row, index) => ({ row, index }))
        .filter(({ index }) => slots[index].active);
    const tolerance = 1e-7;
    let best = null;

    for (let mask = 0; mask < 2 ** activeRows.length; mask += 1) {
        const hessian = [...objective.q];
        const linear = [...objective.p];
        for (let item = 0; item < activeRows.length; item += 1) {
            if (!(mask & (1 << item))) {
                continue;
            }
            const { row } = activeRows[item];
            const [g0, g1] = row.g;
            hessian[0] += 2 * config.slackWeight * g0 * g0;
            hessian[1] += 2 * config.slackWeight * g0 * g1;
            hessian[2] += 2 * config.slackWeight * g1 * g0;
            hessian[3] += 2 * config.slackWeight * g1 * g1;
            linear[0] -= 2 * config.slackWeight * row.h * g0;
            linear[1] -= 2 * config.slackWeight * row.h * g1;
        }

        // Each action component is either free, at its lower bound, or at its
        // upper bound. Nine tiny candidates cover the exact 2-D box optimum.
        for (let status0 = 0; status0 < 3; status0 += 1) {
            for (let status1 = 0; status1 < 3; status1 += 1) {
                const control = [0, 0];
                const fixed0 = status0 !== 0;
                const fixed1 = status1 !== 0;
                if (fixed0) {
                    control[0] = status0 === 1 ? config.actionLow[0] : config.actionHigh[0];
                }
                if (fixed1) {
                    control[1] = status1 === 1 ? config.actionLow[1] : config.actionHigh[1];
                }
                if (!fixed0 && !fixed1) {
                    const determinant = hessian[0] * hessian[3] - hessian[1] * hessian[2];
                    if (Math.abs(determinant) < 1e-14) {
                        continue;
                    }
                    control[0] = (-linear[0] * hessian[3] + hessian[1] * linear[1]) / determinant;
                    control[1] = (hessian[2] * linear[0] - hessian[0] * linear[1]) / determinant;
                } else if (!fixed0) {
                    control[0] = -(linear[0] + hessian[1] * control[1]) / hessian[0];
                } else if (!fixed1) {
                    control[1] = -(linear[1] + hessian[2] * control[0]) / hessian[3];
                }

                if (
                    control[0] < config.actionLow[0] - tolerance
                    || control[0] > config.actionHigh[0] + tolerance
                    || control[1] < config.actionLow[1] - tolerance
                    || control[1] > config.actionHigh[1] + tolerance
                ) {
                    continue;
                }
                const gradient = [
                    hessian[0] * control[0] + hessian[1] * control[1] + linear[0],
                    hessian[2] * control[0] + hessian[3] * control[1] + linear[1]
                ];
                const statuses = [status0, status1];
                if (statuses.some((status, index) => (
                    (status === 0 && Math.abs(gradient[index]) > tolerance)
                    || (status === 1 && gradient[index] < -tolerance)
                    || (status === 2 && gradient[index] > tolerance)
                ))) {
                    continue;
                }

                let consistent = true;
                for (let item = 0; item < activeRows.length; item += 1) {
                    const { row } = activeRows[item];
                    const violation = row.g[0] * control[0] + row.g[1] * control[1] - row.h;
                    const expectedActive = Boolean(mask & (1 << item));
                    if (
                        (expectedActive && violation < -tolerance)
                        || (!expectedActive && violation > tolerance)
                    ) {
                        consistent = false;
                        break;
                    }
                }
                if (!consistent) {
                    continue;
                }
                const objectiveValue = reducedSlackObjective(
                    control,
                    objective,
                    cbfRows,
                    slots,
                    config.slackWeight
                );
                if (!best || objectiveValue < best.objectiveValue) {
                    best = { control, objectiveValue };
                }
            }
        }
    }

    if (!best) {
        throw new Error('Unable to recover a feasible Diff-CVaR QP solution');
    }
    const solution = new Float64Array(variableCount);
    solution[0] = best.control[0];
    solution[1] = best.control[1];
    for (let index = 0; index < cbfRows.length; index += 1) {
        const row = cbfRows[index];
        solution[2 + index] = slots[index].active
            ? Math.max(0, row.g[0] * solution[0] + row.g[1] * solution[1] - row.h)
            : 0;
    }
    return {
        solution,
        iterations: 0,
        stopReason: 'active_set_fallback',
        converged: true,
        bestResidual: 0,
        primalResidual: 0,
        dualResidual: 0,
        complementarity: 0
    };
}

function solveDiffCvarPolicy({
    robot,
    nominalWorldVelocity,
    obstacles,
    beta,
    rSafe,
    config: configOverrides = {}
}, objectiveFactory, cbfFactory) {
    assertFiniteNumber('robot.x', robot?.x);
    assertFiniteNumber('robot.y', robot?.y);
    assertPair('nominalWorldVelocity', nominalWorldVelocity);
    const config = createDiffCvarQpConfig(configOverrides);
    const selected = selectNearestQpObstacles(robot, obstacles, config.topK);
    const slots = buildSlots(robot, selected, beta, rSafe, config.topK);
    const objective = objectiveFactory(config);
    const cbfRows = cbfFactory(slots, config);
    const qp = assembleSlackQp(objective, cbfRows, config);
    const nominalPolicyControl = solveTwoByTwo(
        objective.q,
        [-objective.p[0], -objective.p[1]]
    );
    // With no active obstacles, every CBF row duplicates its non-negative
    // slack row. Solving that deliberately rank-deficient padded system adds
    // no information and can make the Schur factorization singular. Its exact
    // optimum is the box-constrained nominal objective with zero slacks.
    let solver = selected.length === 0
        ? {
            solution: Float64Array.from([
                Math.min(config.actionHigh[0], Math.max(config.actionLow[0], nominalPolicyControl[0])),
                Math.min(config.actionHigh[1], Math.max(config.actionLow[1], nominalPolicyControl[1])),
                ...Array(config.topK).fill(0)
            ]),
            iterations: 0,
            stopReason: 'no_active_constraints',
            converged: true,
            bestResidual: 0,
            primalResidual: 0,
            dualResidual: 0,
            complementarity: 0
        }
        : (() => {
            try {
                return solveDenseInequalityQp({
                    q: qp.q,
                    p: qp.p,
                    g: qp.g,
                    h: qp.h,
                    variableCount: qp.variableCount,
                    inequalityCount: qp.inequalityCount,
                    epsilon: config.qpEpsilon,
                    notImprovedLimit: config.qpNotImprovedLimit,
                    maxIterations: config.qpMaxIterations
                });
            } catch {
                return solveSlackQpActiveSet(
                    objective,
                    cbfRows,
                    slots,
                    config,
                    qp.variableCount
                );
            }
        })();
    let diagnostics = qpDiagnostics(
        qp,
        solver,
        solver.solution,
        cbfRows,
        slots,
        objective,
        nominalWorldVelocity
    );
    if (!diagnostics.feasible) {
        solver = solveSlackQpActiveSet(
            objective,
            cbfRows,
            slots,
            config,
            qp.variableCount
        );
        diagnostics = qpDiagnostics(
            qp,
            solver,
            solver.solution,
            cbfRows,
            slots,
            objective,
            nominalWorldVelocity
        );
    }
    const rawPolicyControl = Array.from(solver.solution.subarray(0, 2));
    const slacks = Array.from(
        solver.solution.subarray(2, 2 + config.topK),
        (value) => Math.max(0, value)
    );
    const transformed = policyActionToEnvironmentAction(
        rawPolicyControl,
        config.actionLow,
        config.actionHigh
    );
    diagnostics.slackMean = slacks.reduce((sum, value, index) => (
        sum + (slots[index].active ? value : 0)
    ), 0) / Math.max(1, selected.length);
    diagnostics.slackMax = selected.length
        ? Math.max(...slacks.slice(0, selected.length))
        : 0;

    return {
        nominalWorldVelocity: Array.from(nominalWorldVelocity, Number),
        nominalPolicyControl,
        rawPolicyControl,
        filteredPolicyControl: rawPolicyControl,
        squashedPolicyControl: transformed.squashed,
        executedAction: transformed.action,
        slacks,
        selectedObstacleIds: selected.map(({ obstacle, index }) => obstacle.id ?? index),
        selectedObstacles: slots
            .filter((slot) => slot.active)
            .map((slot, index) => ({
                id: slot.id,
                originalIndex: slot.originalIndex,
                centerDistance: slot.centerDistance,
                beta: slot.beta,
                rSafe: slot.rSafe,
                slack: slacks[index],
                barrier: cbfRows[index].barrier
            })),
        qpSlots: slots,
        diagnostics
    };
}

/** Run the trained policy's unicycle Diff-CVaR safety layer. */
export function solveDiffCvarUnicycle(input) {
    assertFiniteNumber('robot.theta', input.robot?.theta);
    const result = solveDiffCvarPolicy(
        input,
        (config) => unicycleObjective(
            input.robot.theta,
            config.lookaheadDistance,
            input.nominalWorldVelocity
        ),
        (slots, config) => unicycleCbfRows(input.robot.theta, slots, config)
    );
    return {
        ...result,
        nominalUnicycleControl: result.nominalPolicyControl
    };
}

/** Run the trained policy's single-integrator Diff-CVaR safety layer. */
export function solveDiffCvarSingleIntegrator(input) {
    return solveDiffCvarPolicy(
        input,
        () => singleIntegratorObjective(input.nominalWorldVelocity),
        singleIntegratorCbfRows
    );
}
