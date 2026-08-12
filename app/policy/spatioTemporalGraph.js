const DEFAULT_HISTORY_LENGTH = 3;
const DEFAULT_POSITION_SCALE = 20;
const DEFAULT_VELOCITY_SCALE = 1.5;

function finite(value, fallback = 0) {
    return Number.isFinite(value) ? Number(value) : fallback;
}
function cloneRobot(robot = {}) {
    const theta = finite(robot.theta);
    const speed = finite(robot.v);
    return {
        x: finite(robot.x),
        y: finite(robot.y),
        vx: finite(robot.vx, speed * Math.cos(theta)),
        vy: finite(robot.vy, speed * Math.sin(theta)),
        theta,
        radius: Math.max(0, finite(robot.radius, 0.3))
    };
}

function cloneGoal(goal = {}) {
    return {
        x: finite(goal.x),
        y: finite(goal.y)
    };
}

function cloneObstacle(obstacle, index) {
    return {
        id: String(obstacle.id ?? `obstacle-${index}`),
        x: finite(obstacle.x),
        y: finite(obstacle.y),
        vx: finite(obstacle.vx),
        vy: finite(obstacle.vy),
        radius: Math.max(0, finite(obstacle.radius, 0.4)),
        active: obstacle.active !== false
    };
}

/**
 * Convert a playground scene/snapshot into the immutable state shape consumed by
 * the policy graph. Obstacle identity is preserved by `id`.
 */
export function normalizePolicySnapshot(snapshot = {}) {
    const obstacles = Array.from(snapshot.obstacles ?? [], cloneObstacle)
        .filter((obstacle) => obstacle.active);
    return Object.freeze({
        robot: Object.freeze(cloneRobot(snapshot.robot)),
        goal: Object.freeze(cloneGoal(snapshot.goal)),
        obstacles: Object.freeze(obstacles.map((obstacle) => Object.freeze(obstacle))),
        time: finite(snapshot.time)
    });
}

/**
 * Rolling state history keyed by stable obstacle IDs. The initial scene is
 * repeated, matching the reference evaluator's history initialization.
 */
export class SpatioTemporalHistory {
    constructor({ historyLength = DEFAULT_HISTORY_LENGTH } = {}) {
        if (!Number.isInteger(historyLength) || historyLength <= 0) {
            throw new Error('historyLength must be a positive integer.');
        }
        this.historyLength = historyLength;
        this._frames = [];
    }

    reset(snapshot = null) {
        this._frames = [];
        if (snapshot) {
            this.push(snapshot);
        }
        return this;
    }

    push(snapshot) {
        const frame = normalizePolicySnapshot(snapshot);
        if (this._frames.length === 0) {
            this._frames = Array.from({ length: this.historyLength }, () => frame);
        } else {
            this._frames.push(frame);
            while (this._frames.length > this.historyLength) {
                this._frames.shift();
            }
        }
        return frame;
    }

    get frames() {
        return [...this._frames];
    }

    get current() {
        return this._frames.at(-1) ?? null;
    }

    get ready() {
        return this._frames.length === this.historyLength;
    }
}

function bodyVector(x, y, theta) {
    const cosine = Math.cos(theta);
    const sine = Math.sin(theta);
    return [
        cosine * x + sine * y,
        -sine * x + cosine * y
    ];
}

function obstacleDistance(robot, obstacle) {
    return Math.hypot(obstacle.x - robot.x, obstacle.y - robot.y);
}

function selectGraphObstacles(current, maxObstacles) {
    const active = current.obstacles.filter((obstacle) => obstacle.active);
    active.sort((left, right) => {
        const delta = obstacleDistance(current.robot, left) - obstacleDistance(current.robot, right);
        return delta || left.id.localeCompare(right.id);
    });
    if (!Number.isFinite(maxObstacles)) {
        return active;
    }
    return active.slice(0, Math.max(0, Math.floor(maxObstacles)));
}

function normalizeFrames(input, historyLength) {
    const source = input instanceof SpatioTemporalHistory ? input.frames : Array.from(input ?? []);
    if (source.length === 0) {
        throw new Error('At least one scene frame is required to build a policy graph.');
    }
    const frames = source.map(normalizePolicySnapshot);
    while (frames.length < historyLength) {
        frames.unshift(frames[0]);
    }
    return frames.slice(-historyLength);
}

function makeEntityDescriptors(selectedObstacles) {
    return [
        { id: 'robot', type: 'robot' },
        ...selectedObstacles.map((obstacle) => ({ id: obstacle.id, type: 'obstacle' })),
        { id: 'goal', type: 'goal' }
    ];
}

function frameEntityState(frame, entity) {
    if (entity.type === 'robot') {
        return {
            active: true,
            x: frame.robot.x,
            y: frame.robot.y,
            vx: frame.robot.vx,
            vy: frame.robot.vy,
            radius: frame.robot.radius
        };
    }
    if (entity.type === 'goal') {
        return {
            active: true,
            x: frame.goal.x,
            y: frame.goal.y,
            vx: 0,
            vy: 0,
            radius: 0
        };
    }
    const obstacle = frame.obstacles.find((candidate) => candidate.id === entity.id);
    return obstacle
        ? {
            active: obstacle.active,
            x: obstacle.x,
            y: obstacle.y,
            vx: obstacle.vx,
            vy: obstacle.vy,
            radius: obstacle.radius
        }
        : { active: false, x: 0, y: 0, vx: 0, vy: 0, radius: 0 };
}

function buildVisualization(current, selectedObstacles) {
    const nodes = [
        {
            id: 'robot',
            type: 'robot',
            x: current.robot.x,
            y: current.robot.y,
            radius: current.robot.radius,
            active: true
        },
        ...selectedObstacles.map((obstacle) => ({
            id: obstacle.id,
            type: 'obstacle',
            x: obstacle.x,
            y: obstacle.y,
            radius: obstacle.radius,
            active: true
        })),
        {
            id: 'goal',
            type: 'goal',
            x: current.goal.x,
            y: current.goal.y,
            radius: 0,
            active: true
        }
    ];
    const edges = [];
    for (let first = 0; first < nodes.length; first += 1) {
        for (let second = first + 1; second < nodes.length; second += 1) {
            edges.push({
                sourceId: nodes[first].id,
                targetId: nodes[second].id,
                sourceType: nodes[first].type,
                targetType: nodes[second].type
            });
        }
    }
    return { nodes, edges };
}

/**
 * Build the same sparse spatio-temporal graph tensors as the JAX encoder, but
 * with a dynamic obstacle count. The graph budget only limits policy compute;
 * it never limits the playground's obstacle collection.
 */
export function buildSpatioTemporalGraph(
    history,
    {
        historyLength = DEFAULT_HISTORY_LENGTH,
        maxObstacles = 20,
        positionScale = DEFAULT_POSITION_SCALE,
        velocityScale = DEFAULT_VELOCITY_SCALE
    } = {}
) {
    if (!(positionScale > 0) || !(velocityScale > 0)) {
        throw new Error('positionScale and velocityScale must be positive.');
    }
    const frames = normalizeFrames(history, historyLength);
    const current = frames.at(-1);
    const selectedObstacles = selectGraphObstacles(current, maxObstacles);
    const selectedObstacleIds = selectedObstacles.map((obstacle) => obstacle.id);
    const selectedSet = new Set(selectedObstacleIds);
    const omittedObstacleIds = current.obstacles
        .filter((obstacle) => obstacle.active && !selectedSet.has(obstacle.id))
        .map((obstacle) => obstacle.id);
    const entities = makeEntityDescriptors(selectedObstacles);
    const entityCount = entities.length;
    const nodeCount = frames.length * entityCount;

    const nodeFeatures = new Float32Array(nodeCount * 3);
    const nodeMask = new Uint8Array(nodeCount);
    const positions = new Float32Array(nodeCount * 2);
    const velocities = new Float32Array(nodeCount * 2);
    const radii = new Float32Array(nodeCount);
    const nodeMetadata = [];

    for (let timeIndex = 0; timeIndex < frames.length; timeIndex += 1) {
        const frame = frames[timeIndex];
        for (let entityIndex = 0; entityIndex < entityCount; entityIndex += 1) {
            const entity = entities[entityIndex];
            const state = frameEntityState(frame, entity);
            const nodeIndex = timeIndex * entityCount + entityIndex;
            const typeOffset = entity.type === 'robot' ? 0 : entity.type === 'obstacle' ? 1 : 2;
            nodeMask[nodeIndex] = state.active ? 1 : 0;
            if (state.active) {
                nodeFeatures[nodeIndex * 3 + typeOffset] = 1;
                const relativeX = state.x - frame.robot.x;
                const relativeY = state.y - frame.robot.y;
                const [bodyX, bodyY] = bodyVector(relativeX, relativeY, frame.robot.theta);
                const [bodyVx, bodyVy] = bodyVector(state.vx, state.vy, frame.robot.theta);
                positions[nodeIndex * 2] = bodyX;
                positions[nodeIndex * 2 + 1] = bodyY;
                velocities[nodeIndex * 2] = bodyVx;
                velocities[nodeIndex * 2 + 1] = bodyVy;
                radii[nodeIndex] = state.radius;
            }
            nodeMetadata.push({
                index: nodeIndex,
                timeIndex,
                entityIndex,
                id: entity.id,
                type: entity.type,
                active: state.active,
                x: state.active ? state.x : null,
                y: state.active ? state.y : null
            });
        }
    }

    const spatialEdgeCount = frames.length * entityCount * Math.max(0, entityCount - 1);
    const temporalEdgeCount = Math.max(0, frames.length - 1) * entityCount * 2;
    const edgeCount = spatialEdgeCount + temporalEdgeCount;
    const receivers = new Int32Array(edgeCount);
    const senders = new Int32Array(edgeCount);
    const edgeFeatures = new Float32Array(edgeCount * 6);
    const edgeTypes = new Uint8Array(edgeCount);
    let edgeIndex = 0;

    const setEdge = (receiver, sender, edgeType) => {
        receivers[edgeIndex] = receiver;
        senders[edgeIndex] = sender;
        edgeTypes[edgeIndex] = edgeType;
        const relativeX = positions[sender * 2] - positions[receiver * 2];
        const relativeY = positions[sender * 2 + 1] - positions[receiver * 2 + 1];
        const relativeVx = velocities[sender * 2] - velocities[receiver * 2];
        const relativeVy = velocities[sender * 2 + 1] - velocities[receiver * 2 + 1];
        const clearance = Math.max(
            Math.hypot(relativeX, relativeY) - radii[receiver] - radii[sender],
            0
        );
        const offset = edgeIndex * 6;
        edgeFeatures[offset] = relativeX / positionScale;
        edgeFeatures[offset + 1] = relativeY / positionScale;
        edgeFeatures[offset + 2] = clearance / positionScale;
        edgeFeatures[offset + 3] = relativeVx / velocityScale;
        edgeFeatures[offset + 4] = relativeVy / velocityScale;
        edgeFeatures[offset + 5] = edgeType;
        edgeIndex += 1;
    };

    for (let timeIndex = 0; timeIndex < frames.length; timeIndex += 1) {
        const offset = timeIndex * entityCount;
        for (let receiverEntity = 0; receiverEntity < entityCount; receiverEntity += 1) {
            for (let senderEntity = 0; senderEntity < entityCount; senderEntity += 1) {
                if (receiverEntity !== senderEntity) {
                    setEdge(offset + receiverEntity, offset + senderEntity, 0);
                }
            }
        }
    }
    for (let timeIndex = 0; timeIndex < frames.length - 1; timeIndex += 1) {
        const offset = timeIndex * entityCount;
        const nextOffset = (timeIndex + 1) * entityCount;
        for (let entityIndex = 0; entityIndex < entityCount; entityIndex += 1) {
            setEdge(offset + entityIndex, nextOffset + entityIndex, 1);
            setEdge(nextOffset + entityIndex, offset + entityIndex, 1);
        }
    }

    return {
        historyLength: frames.length,
        frames,
        current,
        entities,
        entityCount,
        nodeCount,
        edgeCount,
        nodeFeatures,
        nodeMask,
        positions,
        velocities,
        radii,
        receivers,
        senders,
        edgeFeatures,
        edgeTypes,
        nodeMetadata,
        selectedObstacleIds,
        selectedObstacles,
        omittedObstacleIds,
        currentRobot: current.robot,
        currentGoal: current.goal,
        currentObstacleNodes: selectedObstacles,
        visualization: buildVisualization(current, selectedObstacles)
    };
}
