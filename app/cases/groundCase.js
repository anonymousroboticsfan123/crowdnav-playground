import { Camera2D } from '../camera.js';
import { clampMagnitude } from '../math.js';
import { Renderer } from '../renderer.js';
import { PlaygroundSimulation } from '../simulation.js';

const TOUCH_PAN_THRESHOLD_PX = 8;
const MIN_PINCH_DISTANCE_PX = 12;

function distanceBetween(a, b) {
    return Math.hypot(a.x - b.x, a.y - b.y);
}

function midpointBetween(a, b) {
    return {
        x: (a.x + b.x) / 2,
        y: (a.y + b.y) / 2
    };
}

export class GroundCase {
    constructor(canvas, config) {
        this.canvas = canvas;
        this.config = config;
        this.simulation = new PlaygroundSimulation(config);
        this.camera = new Camera2D(config);
        this.renderer = new Renderer(canvas, config, this.camera);
        this.interaction = {
            mode: 'goal',
            dragKind: null,
            addStartWorld: null,
            previewObstacle: null,
            panLastScreen: null,
            hoveredObstacleId: null,
            touchPoints: new Map(),
            touchGesture: null
        };
        this.robotModel = config.defaultRobotModel;
        this.setRobotModel(this.robotModel);
    }

    getSnapshot() {
        return {
            type: 'ground',
            ...this.simulation.getSnapshot()
        };
    }

    getModeButtons() {
        return [
            { id: 'goal', label: 'Goal', slot: 'primary' },
            { id: 'add', label: 'Add Obstacle', slot: 'add' },
            { id: 'remove', label: 'Remove', slot: 'remove' }
        ];
    }

    getModeHint() {
        if (this.interaction.mode === 'goal') {
            return 'Click to place a goal. Use mouse wheel to zoom, and right-drag to pan.';
        }
        if (this.interaction.mode === 'add') {
            return 'Click-release for a static obstacle. Drag-release launches the obstacle opposite to the drag.';
        }
        return 'Click an obstacle to remove it. Hover highlights the current target.';
    }

    setMode(mode) {
        this.interaction.mode = mode;
    }

    setRobotModel(model) {
        this.robotModel = model;
        this.simulation.setRobotModel(model);
    }

    setMethod(method) {
        this.simulation.setMethod(method);
    }

    togglePaused() {
        this.simulation.togglePaused();
    }

    setPaused(value) {
        this.simulation.setPaused(value);
    }

    loadReferenceScene() {
        this.simulation.loadReferenceScene();
    }

    randomizeScene() {
        this.simulation.randomizeScene();
    }

    clearScene() {
        this.simulation.clearObstacles();
    }

    resetView() {
        this.camera.reset(this.renderer.viewport);
    }

    setSpeedCap(value) {
        this.simulation.setObstacleSpeedCap(value);
    }

    setRandomCount(value) {
        this.simulation.setRandomObstacleCount(value);
    }

    setControlParam(key, value) {
        this.simulation.setControlParam(key, value);
    }

    getScreenPoint(event) {
        const rect = this.canvas.getBoundingClientRect();
        return {
            x: event.clientX - rect.left,
            y: event.clientY - rect.top
        };
    }

    getWorldPoint(event) {
        return this.camera.screenToWorld(this.getScreenPoint(event), this.renderer.viewport);
    }

    getTouchPair() {
        const points = Array.from(this.interaction.touchPoints.values());
        return points.length >= 2 ? [points[0], points[1]] : null;
    }

    beginTouchPinch() {
        const pair = this.getTouchPair();
        if (!pair) { return; }
        const [first, second] = pair;
        this.interaction.dragKind = 'touch-pinch';
        this.interaction.previewObstacle = null;
        this.interaction.addStartWorld = null;
        this.interaction.panLastScreen = null;
        this.interaction.touchGesture = {
            lastDistance: Math.max(MIN_PINCH_DISTANCE_PX, distanceBetween(first, second)),
            lastMidpoint: midpointBetween(first, second)
        };
    }

    clearTouchInteraction() {
        this.interaction.touchPoints.clear();
        this.interaction.touchGesture = null;
        this.interaction.panLastScreen = null;
        if (this.interaction.dragKind === 'add') {
            this.interaction.previewObstacle = null;
            this.interaction.addStartWorld = null;
            this.interaction.dragKind = null;
        }
        if (this.interaction.dragKind === 'touch-tap'
            || this.interaction.dragKind === 'touch-pan'
            || this.interaction.dragKind === 'touch-pinch') {
            this.interaction.dragKind = null;
        }
    }

    handleTouchPointerDown(event) {
        if (this.simulation.getSnapshot().failure) {
            this.simulation.resetVehicle();
            this.interaction.previewObstacle = null;
            this.interaction.dragKind = null;
            this.clearTouchInteraction();
            return true;
        }

        this.canvas.setPointerCapture?.(event.pointerId);
        const screenPoint = this.getScreenPoint(event);
        this.interaction.touchPoints.set(event.pointerId, screenPoint);

        if (this.interaction.touchPoints.size >= 2) {
            this.beginTouchPinch();
            return true;
        }

        const worldPoint = this.camera.screenToWorld(screenPoint, this.renderer.viewport);
        if (this.interaction.mode === 'add') {
            this.interaction.dragKind = 'add';
            this.interaction.addStartWorld = worldPoint;
            this.interaction.previewObstacle = this.buildPreview(worldPoint, worldPoint);
            return true;
        }

        this.interaction.dragKind = 'touch-tap';
        this.interaction.addStartWorld = worldPoint;
        this.interaction.panLastScreen = screenPoint;
        this.interaction.touchGesture = {
            pointerId: event.pointerId,
            startScreen: screenPoint,
            lastScreen: screenPoint
        };
        return true;
    }

    handleTouchPointerMove(event) {
        if (!this.interaction.touchPoints.has(event.pointerId)) {
            return true;
        }

        const current = this.getScreenPoint(event);
        this.interaction.touchPoints.set(event.pointerId, current);

        if (this.interaction.touchPoints.size >= 2) {
            if (this.interaction.dragKind !== 'touch-pinch') {
                this.beginTouchPinch();
            }
            const pair = this.getTouchPair();
            const gesture = this.interaction.touchGesture;
            if (!pair || !gesture) { return true; }
            const [first, second] = pair;
            const distance = Math.max(MIN_PINCH_DISTANCE_PX, distanceBetween(first, second));
            const midpoint = midpointBetween(first, second);
            const zoomFactor = distance / gesture.lastDistance;
            if (Number.isFinite(zoomFactor) && zoomFactor > 0) {
                this.camera.zoomByFactorAtScreenPoint(zoomFactor, midpoint, this.renderer.viewport);
            }
            this.camera.panByScreenDelta(
                midpoint.x - gesture.lastMidpoint.x,
                midpoint.y - gesture.lastMidpoint.y,
                this.renderer.viewport
            );
            gesture.lastDistance = distance;
            gesture.lastMidpoint = midpoint;
            return true;
        }

        if (this.interaction.dragKind === 'add') {
            this.interaction.previewObstacle = this.buildPreview(this.interaction.addStartWorld, this.getWorldPoint(event));
            return true;
        }

        const gesture = this.interaction.touchGesture;
        if (!gesture || gesture.pointerId !== event.pointerId) {
            return true;
        }

        const moved = distanceBetween(gesture.startScreen, current);
        if (this.interaction.dragKind === 'touch-tap' && moved >= TOUCH_PAN_THRESHOLD_PX) {
            this.interaction.dragKind = 'touch-pan';
        }

        if (this.interaction.dragKind === 'touch-pan') {
            this.camera.panByScreenDelta(
                current.x - gesture.lastScreen.x,
                current.y - gesture.lastScreen.y,
                this.renderer.viewport
            );
            gesture.lastScreen = current;
        }

        return true;
    }

    handleTouchPointerUp(event) {
        const wasPinching = this.interaction.dragKind === 'touch-pinch';
        this.interaction.touchPoints.delete(event.pointerId);

        if (wasPinching) {
            if (this.interaction.touchPoints.size >= 2) {
                this.beginTouchPinch();
            } else {
                this.interaction.dragKind = null;
                this.interaction.touchGesture = null;
                this.interaction.panLastScreen = null;
            }
            return true;
        }

        if (this.interaction.dragKind === 'add') {
            const worldPoint = this.getWorldPoint(event);
            const preview = this.buildPreview(this.interaction.addStartWorld, worldPoint);
            const dragMagnitude = Math.hypot(
                worldPoint.x - this.interaction.addStartWorld.x,
                worldPoint.y - this.interaction.addStartWorld.y
            );
            const velocity = dragMagnitude < this.config.obstacle.staticDragThreshold ? [0, 0] : preview.velocity;
            this.simulation.spawnObstacle({
                x: this.interaction.addStartWorld.x,
                y: this.interaction.addStartWorld.y,
                radius: this.config.obstacle.defaultRadius,
                vx: velocity[0],
                vy: velocity[1],
                source: 'user'
            });
            this.interaction.previewObstacle = null;
            this.interaction.addStartWorld = null;
            this.interaction.dragKind = null;
            this.interaction.touchGesture = null;
            return true;
        }

        if (this.interaction.dragKind === 'touch-pan') {
            this.interaction.dragKind = null;
            this.interaction.touchGesture = null;
            this.interaction.panLastScreen = null;
            return true;
        }

        if (this.interaction.dragKind === 'touch-tap') {
            const worldPoint = this.getWorldPoint(event);
            if (this.interaction.mode === 'goal') {
                this.simulation.setGoal(worldPoint);
            } else if (this.interaction.mode === 'remove') {
                this.simulation.removeObstacleAt(worldPoint);
                this.interaction.hoveredObstacleId = null;
            }
        }

        this.interaction.dragKind = null;
        this.interaction.touchGesture = null;
        this.interaction.panLastScreen = null;
        return true;
    }

    buildPreview(center, current) {
        const rawVelocity = [
            (center.x - current.x) * this.config.obstacle.launchVelocityScale,
            (center.y - current.y) * this.config.obstacle.launchVelocityScale
        ];
        const velocity = clampMagnitude(rawVelocity, this.simulation.obstacleSpeedCap);
        const path = [];
        const obstacle = {
            x: center.x,
            y: center.y,
            vx: velocity[0],
            vy: velocity[1],
            radius: this.config.obstacle.defaultRadius
        };

        const previewSteps = Math.floor(this.config.obstacle.previewHorizon / this.config.world.dt);
        for (let index = 0; index < previewSteps; index += 1) {
            obstacle.x += obstacle.vx * this.config.world.dt;
            obstacle.y += obstacle.vy * this.config.world.dt;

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

            if (index % 3 === 0) {
                path.push({ x: obstacle.x, y: obstacle.y });
            }
        }

        return {
            center,
            radius: this.config.obstacle.defaultRadius,
            velocity,
            path
        };
    }

    handlePointerDown(event) {
        if (event.pointerType === 'touch') {
            return this.handleTouchPointerDown(event);
        }

        if (this.simulation.getSnapshot().failure) {
            this.simulation.resetVehicle();
            this.interaction.previewObstacle = null;
            this.interaction.dragKind = null;
            return true;
        }

        this.canvas.setPointerCapture?.(event.pointerId);
        if (event.button === 1 || event.button === 2 || event.altKey) {
            this.interaction.dragKind = 'pan';
            this.interaction.panLastScreen = this.getScreenPoint(event);
            return true;
        }

        const worldPoint = this.getWorldPoint(event);
        if (this.interaction.mode === 'add') {
            this.interaction.dragKind = 'add';
            this.interaction.addStartWorld = worldPoint;
            this.interaction.previewObstacle = this.buildPreview(worldPoint, worldPoint);
            return true;
        }

        this.interaction.dragKind = 'tap';
        this.interaction.addStartWorld = worldPoint;
        return true;
    }

    handlePointerMove(event) {
        if (event.pointerType === 'touch') {
            return this.handleTouchPointerMove(event);
        }

        if (this.interaction.dragKind === 'pan') {
            const current = this.getScreenPoint(event);
            this.camera.panByScreenDelta(
                current.x - this.interaction.panLastScreen.x,
                current.y - this.interaction.panLastScreen.y,
                this.renderer.viewport
            );
            this.interaction.panLastScreen = current;
            return true;
        }

        if (this.interaction.dragKind === 'add') {
            this.interaction.previewObstacle = this.buildPreview(this.interaction.addStartWorld, this.getWorldPoint(event));
            return true;
        }

        if (this.interaction.mode === 'remove') {
            const hovered = this.simulation.findObstacleAt(this.getWorldPoint(event));
            this.interaction.hoveredObstacleId = hovered?.id ?? null;
        }
        return true;
    }

    handlePointerUp(event) {
        if (event.pointerType === 'touch') {
            return this.handleTouchPointerUp(event);
        }

        if (this.interaction.dragKind === 'pan') {
            this.interaction.dragKind = null;
            this.interaction.panLastScreen = null;
            return true;
        }

        const worldPoint = this.getWorldPoint(event);
        if (this.interaction.dragKind === 'add') {
            const preview = this.buildPreview(this.interaction.addStartWorld, worldPoint);
            const dragMagnitude = Math.hypot(
                worldPoint.x - this.interaction.addStartWorld.x,
                worldPoint.y - this.interaction.addStartWorld.y
            );
            const velocity = dragMagnitude < this.config.obstacle.staticDragThreshold ? [0, 0] : preview.velocity;
            this.simulation.spawnObstacle({
                x: this.interaction.addStartWorld.x,
                y: this.interaction.addStartWorld.y,
                radius: this.config.obstacle.defaultRadius,
                vx: velocity[0],
                vy: velocity[1],
                source: 'user'
            });
            this.interaction.previewObstacle = null;
            this.interaction.addStartWorld = null;
            this.interaction.dragKind = null;
            return true;
        }

        if (this.interaction.dragKind === 'tap') {
            if (this.interaction.mode === 'goal') {
                this.simulation.setGoal(worldPoint);
            } else if (this.interaction.mode === 'remove') {
                this.simulation.removeObstacleAt(worldPoint);
                this.interaction.hoveredObstacleId = null;
            }
        }

        this.interaction.dragKind = null;
        return true;
    }

    handlePointerLeave() {
        if (!this.interaction.dragKind) {
            this.interaction.hoveredObstacleId = null;
        }
        if (this.interaction.touchPoints.size) {
            this.clearTouchInteraction();
        }
    }

    handleWheel(event) {
        this.camera.zoomAtScreenPoint(event.deltaY, this.getScreenPoint(event), this.renderer.viewport);
        return true;
    }

    step(now) {
        this.simulation.step(now);
    }

    render() {
        const snapshot = this.getSnapshot();
        this.renderer.resize();
        const isUserAdjustingCamera = this.interaction.dragKind === 'pan'
            || this.interaction.dragKind === 'touch-pan'
            || this.interaction.dragKind === 'touch-pinch';
        this.camera.updateFollow(this.renderer.viewport, snapshot.robot, isUserAdjustingCamera);
        return this.renderer.render(snapshot, this.interaction);
    }
}
