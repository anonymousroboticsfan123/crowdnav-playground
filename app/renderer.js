import { ROBOT_MODELS } from './config.js';
import { lerp } from './math.js';

function roundedRectPath(ctx, x, y, width, height, radius) {
    const r = Math.min(radius, width / 2, height / 2);
    ctx.beginPath();
    ctx.moveTo(x + r, y);
    ctx.lineTo(x + width - r, y);
    ctx.quadraticCurveTo(x + width, y, x + width, y + r);
    ctx.lineTo(x + width, y + height - r);
    ctx.quadraticCurveTo(x + width, y + height, x + width - r, y + height);
    ctx.lineTo(x + r, y + height);
    ctx.quadraticCurveTo(x, y + height, x, y + height - r);
    ctx.lineTo(x, y + r);
    ctx.quadraticCurveTo(x, y, x + r, y);
}

function withAlpha(hex, alpha) {
    const clean = hex.replace('#', '');
    const r = Number.parseInt(clean.slice(0, 2), 16);
    const g = Number.parseInt(clean.slice(2, 4), 16);
    const b = Number.parseInt(clean.slice(4, 6), 16);
    return `rgba(${r}, ${g}, ${b}, ${alpha})`;
}

function rotateLocalPoint(x, y, angle) {
    const c = Math.cos(angle);
    const s = Math.sin(angle);
    return {
        x: c * x - s * y,
        y: s * x + c * y
    };
}

function offsetPoint(origin, localPoint) {
    return {
        x: origin.x + localPoint.x,
        y: origin.y + localPoint.y
    };
}

export class Renderer {
    constructor(canvas, config, camera) {
        this.canvas = canvas;
        this.ctx = canvas.getContext('2d');
        this.config = config;
        this.camera = camera;
        this.viewport = { width: 1, height: 1, dpr: 1 };
    }

    resize() {
        const rect = this.canvas.getBoundingClientRect();
        const width = Math.max(1, Math.round(rect.width));
        const height = Math.max(1, Math.round(rect.height));
        const dpr = window.devicePixelRatio || 1;

        if (this.canvas.width !== Math.round(width * dpr) || this.canvas.height !== Math.round(height * dpr)) {
            this.canvas.width = Math.round(width * dpr);
            this.canvas.height = Math.round(height * dpr);
        }

        this.viewport = { width, height, dpr };
        return this.viewport;
    }

    beginScreenSpace() {
        this.ctx.setTransform(this.viewport.dpr, 0, 0, this.viewport.dpr, 0, 0);
    }

    beginWorldSpace() {
        const transform = this.camera.getTransform(this.viewport);
        this.ctx.setTransform(
            transform.scale * this.viewport.dpr,
            0,
            0,
            -transform.scale * this.viewport.dpr,
            transform.tx * this.viewport.dpr,
            transform.ty * this.viewport.dpr
        );
    }

    clear() {
        this.beginScreenSpace();
        const gradient = this.ctx.createLinearGradient(0, 0, this.viewport.width, this.viewport.height);
        gradient.addColorStop(0, '#0a0f1c');
        gradient.addColorStop(0.5, '#121826');
        gradient.addColorStop(1, '#070b13');
        this.ctx.fillStyle = gradient;
        this.ctx.fillRect(0, 0, this.viewport.width, this.viewport.height);
    }

    getVisibleWorldBounds() {
        const topLeft = this.camera.screenToWorld({ x: 0, y: 0 }, this.viewport);
        const bottomRight = this.camera.screenToWorld(
            { x: this.viewport.width, y: this.viewport.height },
            this.viewport
        );
        return {
            left: Math.min(topLeft.x, bottomRight.x),
            right: Math.max(topLeft.x, bottomRight.x),
            bottom: Math.min(topLeft.y, bottomRight.y),
            top: Math.max(topLeft.y, bottomRight.y)
        };
    }

    drawWorldBackdrop() {
        this.beginWorldSpace();
        const visible = this.getVisibleWorldBounds();
        const gridLeft = Math.floor(visible.left) - 1;
        const gridRight = Math.ceil(visible.right) + 1;
        const gridBottom = Math.floor(visible.bottom) - 1;
        const gridTop = Math.ceil(visible.top) + 1;

        this.ctx.fillStyle = '#111827';
        this.ctx.fillRect(0, 0, this.config.world.width, this.config.world.height);

        this.ctx.strokeStyle = 'rgba(148, 163, 184, 0.16)';
        this.ctx.lineWidth = 0.018;
        for (let x = gridLeft; x <= gridRight; x += 1) {
            this.ctx.beginPath();
            this.ctx.moveTo(x, gridBottom);
            this.ctx.lineTo(x, gridTop);
            this.ctx.stroke();
        }
        for (let y = gridBottom; y <= gridTop; y += 1) {
            this.ctx.beginPath();
            this.ctx.moveTo(gridLeft, y);
            this.ctx.lineTo(gridRight, y);
            this.ctx.stroke();
        }

        this.ctx.save();
        this.ctx.lineJoin = 'round';
        this.ctx.lineCap = 'round';
        this.ctx.setLineDash([0.42, 0.28]);
        this.ctx.lineDashOffset = 0.1;
        this.ctx.strokeStyle = 'rgba(56, 189, 248, 0.18)';
        this.ctx.lineWidth = 0.16;
        this.ctx.strokeRect(0, 0, this.config.world.width, this.config.world.height);
        this.ctx.strokeStyle = 'rgba(226, 232, 240, 0.72)';
        this.ctx.lineWidth = 0.055;
        this.ctx.strokeRect(0, 0, this.config.world.width, this.config.world.height);
        this.ctx.restore();
    }

    drawTrail(trail) {
        if (trail.length < 2) {
            return;
        }
        this.beginWorldSpace();
        this.ctx.lineWidth = 0.05;
        this.ctx.lineCap = 'round';
        this.ctx.lineJoin = 'round';

        for (let index = 1; index < trail.length; index += 1) {
            const alpha = lerp(0.08, 0.36, index / trail.length);
            this.ctx.strokeStyle = `rgba(56, 189, 248, ${alpha})`;
            this.ctx.beginPath();
            this.ctx.moveTo(trail[index - 1].x, trail[index - 1].y);
            this.ctx.lineTo(trail[index].x, trail[index].y);
            this.ctx.stroke();
        }
    }

    getPolicyGraph(snapshot) {
        const graph = snapshot.controller?.graph;
        if (!graph) {
            return { nodes: [], edges: [] };
        }
        return {
            nodes: graph.currentNodes ?? graph.visualization?.nodes ?? [],
            edges: graph.currentEdges ?? graph.visualization?.edges ?? []
        };
    }

    drawPolicyGraphEdges(snapshot) {
        if (!['rl-diff-cvar', 'rl-ppo-gnn'].includes(snapshot.controllerMode)) {
            return;
        }
        const { nodes } = this.getPolicyGraph(snapshot);
        const robotNode = nodes.find((node) => node.type === 'robot');
        const obstacleNodes = nodes.filter((node) => node.type === 'obstacle');
        if (!robotNode || obstacleNodes.length === 0) {
            return;
        }
        this.beginWorldSpace();
        this.ctx.save();
        this.ctx.strokeStyle = 'rgba(167, 139, 250, 0.16)';
        this.ctx.lineWidth = 0.022;
        for (const obstacle of obstacleNodes) {
            this.ctx.beginPath();
            this.ctx.moveTo(robotNode.x, robotNode.y);
            this.ctx.lineTo(obstacle.x, obstacle.y);
            this.ctx.stroke();
        }
        this.ctx.restore();
    }

    drawLearnedSafetyRings(snapshot) {
        if (snapshot.controllerMode !== 'rl-diff-cvar') {
            return;
        }
        const { nodes } = this.getPolicyGraph(snapshot);
        const rSafeById = snapshot.controller.policy?.rSafeById ?? {};
        const qpIds = new Set(snapshot.controller.qp?.selectedObstacleIds ?? []);
        const obstacleNodes = nodes.filter((node) => (
            node.type === 'obstacle'
            && qpIds.has(node.id)
            && Number.isFinite(Number(rSafeById[node.id]))
        ));
        if (obstacleNodes.length === 0) {
            return;
        }

        this.beginWorldSpace();
        this.ctx.save();
        this.ctx.setLineDash([0.14, 0.1]);
        for (const obstacle of obstacleNodes) {
            const learnedSafeDistance = Number(rSafeById[obstacle.id]);
            const visualEnvelopeRadius = Math.max(
                obstacle.radius ?? 0,
                learnedSafeDistance - snapshot.robotSpec.radius
            );
            this.ctx.fillStyle = 'rgba(45, 212, 191, 0.075)';
            this.ctx.strokeStyle = 'rgba(45, 212, 191, 0.66)';
            this.ctx.lineWidth = 0.05;
            this.ctx.beginPath();
            this.ctx.arc(
                obstacle.x,
                obstacle.y,
                visualEnvelopeRadius,
                0,
                Math.PI * 2
            );
            this.ctx.fill();
            this.ctx.stroke();
        }
        this.ctx.setLineDash([]);
        this.ctx.restore();
    }

    drawPolicyGraphNodes(snapshot) {
        if (!['rl-diff-cvar', 'rl-ppo-gnn'].includes(snapshot.controllerMode)) {
            return;
        }
        const { nodes } = this.getPolicyGraph(snapshot);
        if (nodes.length === 0) {
            return;
        }
        const qpIds = new Set(snapshot.controller.qp?.selectedObstacleIds ?? []);
        this.beginWorldSpace();
        this.ctx.save();
        for (const node of nodes) {
            const color = node.type === 'robot'
                ? '#38bdf8'
                : node.type === 'goal'
                ? '#4ade80'
                : qpIds.has(node.id)
                ? '#fb7185'
                : '#a78bfa';
            const radius = node.type === 'goal'
                ? 0.23
                : Math.max(0.16, (node.radius ?? 0.28) + 0.1);
            this.ctx.strokeStyle = color;
            this.ctx.fillStyle = withAlpha(color, node.type === 'obstacle' ? 0.1 : 0.08);
            this.ctx.lineWidth = qpIds.has(node.id) ? 0.065 : 0.045;
            this.ctx.setLineDash(node.type === 'obstacle' ? [0.09, 0.07] : []);
            this.ctx.beginPath();
            this.ctx.arc(node.x, node.y, radius, 0, Math.PI * 2);
            this.ctx.fill();
            this.ctx.stroke();
        }
        this.ctx.setLineDash([]);
        this.ctx.restore();
    }

    drawPolicyVectors(snapshot) {
        if (snapshot.controllerMode !== 'rl-diff-cvar') {
            return;
        }
        const nominal = snapshot.controller.nominal?.uRef;
        const filtered = snapshot.controller.solve?.filteredWorldVelocity;
        if (!nominal || !filtered) {
            return;
        }
        const origin = snapshot.robot;
        const arrowScale = 0.72;
        this.beginWorldSpace();
        this.drawArrowWorld(
            origin,
            {
                x: origin.x + nominal[0] * arrowScale,
                y: origin.y + nominal[1] * arrowScale
            },
            '#facc15',
            0.05
        );
        this.drawArrowWorld(
            origin,
            {
                x: origin.x + filtered[0] * arrowScale,
                y: origin.y + filtered[1] * arrowScale
            },
            '#fb7185',
            0.045
        );
    }

    getAdaptiveRiskIndicators(snapshot) {
        const policy = snapshot.controller.policy;
        const configuredRange = policy?.betaRange ?? { min: 0.05, max: 0.5 };
        const minimum = Number(configuredRange.min);
        const maximum = Number(configuredRange.max);
        if (!(Number.isFinite(minimum) && Number.isFinite(maximum) && maximum > minimum)) {
            return null;
        }

        const obstaclesById = new Map(
            snapshot.obstacles.map((obstacle) => [obstacle.id, obstacle])
        );
        const indicators = (snapshot.controller.qp?.selectedObstacles ?? [])
            .map((selected) => {
                const obstacle = obstaclesById.get(selected.id);
                const beta = Number(selected.beta);
                if (!obstacle || !Number.isFinite(beta)) {
                    return null;
                }
                return {
                    id: selected.id,
                    obstacle,
                    beta: Math.min(maximum, Math.max(minimum, beta))
                };
            })
            .filter(Boolean);
        if (indicators.length === 0) {
            return null;
        }
        return { minimum, maximum, indicators };
    }

    drawAdaptiveRiskIndicators(snapshot) {
        if (snapshot.controllerMode !== 'rl-diff-cvar') {
            return;
        }
        const risk = this.getAdaptiveRiskIndicators(snapshot);
        if (!risk) {
            return;
        }

        const width = 78;
        const height = 27;
        const margin = 7;
        const topHudMargin = 82;
        const transform = this.camera.getTransform(this.viewport);
        const occupied = [];
        const screenIndicators = risk.indicators
            .map((indicator) => ({
                ...indicator,
                origin: this.camera.worldToScreen(indicator.obstacle, this.viewport),
                radiusPixels: (indicator.obstacle.radius ?? 0.4) * transform.scale
            }))
            .filter((indicator) => (
                indicator.origin.x + indicator.radiusPixels >= 0
                && indicator.origin.x - indicator.radiusPixels <= this.viewport.width
                && indicator.origin.y + indicator.radiusPixels >= 0
                && indicator.origin.y - indicator.radiusPixels <= this.viewport.height
            ));
        const placements = screenIndicators.map((indicator) => {
            const { origin, radiusPixels } = indicator;
            const clearance = radiusPixels + 7;
            const offsets = [
                [-width / 2, -height - clearance],
                [-width / 2, clearance],
                [-width - clearance, -height / 2],
                [clearance, -height / 2],
                [-width - 10, -height - clearance],
                [10, -height - clearance],
                [-width - 10, clearance],
                [10, clearance],
                [-width / 2, -2 * height - clearance - 8],
                [-width / 2, clearance + height + 8],
                [-2 * width - clearance - 8, -height / 2],
                [clearance + width + 8, -height / 2]
            ];
            let chosen = null;
            let bestCandidate = null;
            let bestOverlapArea = Infinity;
            for (const [offsetX, offsetY] of offsets) {
                const x = Math.max(
                    margin,
                    Math.min(this.viewport.width - width - margin, origin.x + offsetX)
                );
                const y = Math.max(
                    topHudMargin,
                    Math.min(this.viewport.height - height - margin, origin.y + offsetY)
                );
                const candidate = { x, y, width, height };
                const overlapArea = occupied.reduce((sum, placed) => {
                    const overlapWidth = Math.max(0, Math.min(
                        candidate.x + candidate.width + 5,
                        placed.x + placed.width + 5
                    ) - Math.max(candidate.x, placed.x));
                    const overlapHeight = Math.max(0, Math.min(
                        candidate.y + candidate.height + 5,
                        placed.y + placed.height + 5
                    ) - Math.max(candidate.y, placed.y));
                    return sum + overlapWidth * overlapHeight;
                }, 0);
                if (overlapArea < bestOverlapArea) {
                    bestCandidate = candidate;
                    bestOverlapArea = overlapArea;
                }
                if (overlapArea === 0) {
                    chosen = candidate;
                    break;
                }
            }
            if (!chosen) {
                chosen = bestCandidate;
            }
            occupied.push(chosen);
            return {
                ...indicator,
                ...chosen,
                origin,
                radiusPixels,
                fraction: (indicator.beta - risk.minimum) / (risk.maximum - risk.minimum)
            };
        });

        this.beginScreenSpace();
        this.ctx.save();
        this.ctx.strokeStyle = 'rgba(226, 232, 240, 0.34)';
        this.ctx.lineWidth = 1;
        for (const placement of placements) {
            const targetX = Math.max(
                placement.x + 5,
                Math.min(placement.x + placement.width - 5, placement.origin.x)
            );
            const targetY = placement.origin.y < placement.y
                ? placement.y
                : placement.origin.y > placement.y + placement.height
                ? placement.y + placement.height
                : Math.max(
                    placement.y + 5,
                    Math.min(placement.y + placement.height - 5, placement.origin.y)
                );
            const dx = targetX - placement.origin.x;
            const dy = targetY - placement.origin.y;
            const length = Math.hypot(dx, dy) || 1;
            const startX = placement.origin.x + dx / length * placement.radiusPixels;
            const startY = placement.origin.y + dy / length * placement.radiusPixels;
            this.ctx.beginPath();
            this.ctx.moveTo(startX, startY);
            this.ctx.lineTo(targetX, targetY);
            this.ctx.stroke();
        }

        for (const placement of placements) {
            const barX = placement.x + 7;
            const barY = placement.y + 15;
            const barWidth = placement.width - 14;
            const barHeight = 5;
            const markerX = barX + placement.fraction * barWidth;

            this.ctx.fillStyle = 'rgba(8, 15, 30, 0.9)';
            this.ctx.strokeStyle = 'rgba(148, 163, 184, 0.36)';
            this.ctx.lineWidth = 1;
            roundedRectPath(
                this.ctx,
                placement.x,
                placement.y,
                placement.width,
                placement.height,
                7
            );
            this.ctx.fill();
            this.ctx.stroke();

            this.ctx.font = '500 9px "IBM Plex Mono", monospace';
            this.ctx.textAlign = 'center';
            this.ctx.fillStyle = '#e2e8f0';
            this.ctx.fillText(`β ${placement.beta.toFixed(3)}`, placement.x + width / 2, placement.y + 10);

            this.ctx.fillStyle = 'rgba(148, 163, 184, 0.28)';
            roundedRectPath(this.ctx, barX, barY, barWidth, barHeight, barHeight / 2);
            this.ctx.fill();

            const gradient = this.ctx.createLinearGradient(barX, 0, barX + barWidth, 0);
            gradient.addColorStop(0, '#2dd4bf');
            gradient.addColorStop(1, '#fb7185');
            this.ctx.fillStyle = gradient;
            roundedRectPath(
                this.ctx,
                barX,
                barY,
                Math.max(barHeight, markerX - barX),
                barHeight,
                barHeight / 2
            );
            this.ctx.fill();

            this.ctx.fillStyle = '#f8fafc';
            this.ctx.strokeStyle = '#0f172a';
            this.ctx.lineWidth = 1.25;
            this.ctx.beginPath();
            this.ctx.arc(markerX, barY + barHeight / 2, 3.25, 0, Math.PI * 2);
            this.ctx.fill();
            this.ctx.stroke();

        }
        this.ctx.restore();
    }

    drawGoal(goal) {
        this.beginWorldSpace();
        this.ctx.strokeStyle = '#22c55e';
        this.ctx.lineWidth = 0.05;
        this.ctx.setLineDash([0.18, 0.12]);
        this.ctx.beginPath();
        this.ctx.arc(goal.x, goal.y, 0.36, 0, Math.PI * 2);
        this.ctx.stroke();
        this.ctx.setLineDash([]);

        this.ctx.beginPath();
        this.ctx.moveTo(goal.x - 0.16, goal.y);
        this.ctx.lineTo(goal.x + 0.16, goal.y);
        this.ctx.moveTo(goal.x, goal.y - 0.16);
        this.ctx.lineTo(goal.x, goal.y + 0.16);
        this.ctx.stroke();

        this.ctx.fillStyle = '#4ade80';
        this.ctx.beginPath();
        this.ctx.arc(goal.x, goal.y, 0.06, 0, Math.PI * 2);
        this.ctx.fill();
    }

    drawObstacles(snapshot, uiState) {
        const constrainedIds = new Set(snapshot.controller.constrainedObstacles.map((obstacle) => obstacle.id));
        const graphIds = new Set(snapshot.controller.graph?.obstacleIds
            ?? snapshot.controller.graph?.selectedObstacleIds
            ?? []);
        const hoveredId = uiState.hoveredObstacleId;

        this.beginWorldSpace();
        for (const obstacle of snapshot.obstacles) {
            const isConstrained = constrainedIds.has(obstacle.id);
            const isGraphActive = graphIds.has(obstacle.id);
            const isHovered = hoveredId === obstacle.id;
            this.ctx.fillStyle = isConstrained
                ? 'rgba(248, 113, 113, 0.46)'
                : isGraphActive
                ? 'rgba(167, 139, 250, 0.36)'
                : 'rgba(148, 163, 184, 0.28)';
            this.ctx.strokeStyle = isHovered
                ? '#fde68a'
                : isConstrained
                ? '#ef4444'
                : isGraphActive
                ? '#a78bfa'
                : '#64748b';
            this.ctx.lineWidth = isHovered ? 0.07 : 0.04;
            this.ctx.beginPath();
            this.ctx.arc(obstacle.x, obstacle.y, obstacle.radius, 0, Math.PI * 2);
            this.ctx.fill();
            this.ctx.stroke();

            const speed = Math.hypot(obstacle.vx, obstacle.vy);
            if (speed > 0.02) {
                this.drawArrowWorld(
                    { x: obstacle.x, y: obstacle.y },
                    { x: obstacle.x + obstacle.vx, y: obstacle.y + obstacle.vy },
                    isConstrained ? '#fb7185' : '#94a3b8',
                    0.03
                );
            }
        }
    }

    drawArrowWorld(start, end, color, lineWidth = 0.028) {
        const dx = end.x - start.x;
        const dy = end.y - start.y;
        const angle = Math.atan2(dy, dx);
        const headLength = 0.14;

        this.ctx.strokeStyle = color;
        this.ctx.fillStyle = color;
        this.ctx.lineWidth = lineWidth;
        this.ctx.beginPath();
        this.ctx.moveTo(start.x, start.y);
        this.ctx.lineTo(end.x, end.y);
        this.ctx.stroke();

        this.ctx.beginPath();
        this.ctx.moveTo(end.x, end.y);
        this.ctx.lineTo(end.x - headLength * Math.cos(angle - Math.PI / 8), end.y - headLength * Math.sin(angle - Math.PI / 8));
        this.ctx.lineTo(end.x - headLength * Math.cos(angle + Math.PI / 8), end.y - headLength * Math.sin(angle + Math.PI / 8));
        this.ctx.closePath();
        this.ctx.fill();
    }

    drawOverlays(snapshot) {
        this.beginWorldSpace();
        snapshot.controller.overlays.forEach((overlay, index) => {
            const color = this.config.palette[index % this.config.palette.length];
            if (overlay.type === 'cone') {
                this.ctx.fillStyle = withAlpha(color, 0.1);
                this.ctx.strokeStyle = withAlpha(color, 0.72);
                this.ctx.lineWidth = 0.03;
                this.ctx.setLineDash([0.2, 0.12]);
                this.ctx.beginPath();
                this.ctx.moveTo(overlay.points[0].x, overlay.points[0].y);
                for (const point of overlay.points.slice(1)) {
                    this.ctx.lineTo(point.x, point.y);
                }
                this.ctx.closePath();
                this.ctx.fill();
                this.ctx.stroke();
                this.ctx.setLineDash([]);
            } else if (overlay.type === 'parabola') {
                this.ctx.strokeStyle = withAlpha(color, 0.9);
                this.ctx.lineWidth = 0.04;
                this.ctx.beginPath();
                this.ctx.moveTo(overlay.points[0].x, overlay.points[0].y);
                for (const point of overlay.points.slice(1)) {
                    this.ctx.lineTo(point.x, point.y);
                }
                this.ctx.stroke();
            }

            this.drawArrowWorld(overlay.arrow.start, overlay.arrow.end, withAlpha(color, 0.92), 0.025);
        });
    }

    drawRobot(snapshot) {
        const { robot } = snapshot;
        const robotSpec = snapshot.robotSpec;
        const bodyColor = '#38bdf8';
        const outline = snapshot.failure ? '#ef4444' : '#e2e8f0';

        if (snapshot.robotModel === ROBOT_MODELS.UNICYCLE) {
            this.drawDynamicUnicycleRobot(robot, robotSpec, bodyColor, outline);
            return;
        }
        this.drawDoubleIntegrator2DRobot(robot, robotSpec, bodyColor, outline);
    }

    drawDoubleIntegrator2DRobot(robot, robotSpec, bodyColor, outline) {
        this.beginWorldSpace();
        // outer ring
        this.ctx.fillStyle = bodyColor;
        this.ctx.strokeStyle = outline;
        this.ctx.lineWidth = 0.034;
        this.ctx.beginPath();
        this.ctx.arc(robot.x, robot.y, robotSpec.radius, 0, Math.PI * 2);
        this.ctx.fill();
        this.ctx.stroke();

        // inner accent ring
        this.ctx.fillStyle = 'rgba(226, 232, 240, 0.14)';
        this.ctx.beginPath();
        this.ctx.arc(robot.x, robot.y, robotSpec.radius * 0.48, 0, Math.PI * 2);
        this.ctx.fill();

        // velocity arrow showing current direction & magnitude
        const speed = Math.hypot(robot.vx, robot.vy);
        if (speed > 0.05) {
            const arrowLen = Math.min(speed * 0.38, robotSpec.radius * 1.6);
            const ux = robot.vx / speed;
            const uy = robot.vy / speed;
            this.drawArrowWorld(
                { x: robot.x, y: robot.y },
                { x: robot.x + ux * arrowLen, y: robot.y + uy * arrowLen },
                '#f8fafc',
                0.03
            );
        } else {
            // stationary dot
            this.ctx.fillStyle = '#f8fafc';
            this.ctx.beginPath();
            this.ctx.arc(robot.x, robot.y, robotSpec.radius * 0.16, 0, Math.PI * 2);
            this.ctx.fill();
        }
    }

    drawDynamicUnicycleRobot(robot, robotSpec, bodyColor, outline) {
        this.beginWorldSpace();
        this.ctx.fillStyle = bodyColor;
        this.ctx.strokeStyle = outline;
        this.ctx.lineWidth = 0.034;
        this.ctx.beginPath();
        this.ctx.arc(robot.x, robot.y, robotSpec.radius, 0, Math.PI * 2);
        this.ctx.fill();
        this.ctx.stroke();

        this.ctx.fillStyle = 'rgba(226, 232, 240, 0.16)';
        this.ctx.beginPath();
        this.ctx.arc(robot.x, robot.y, robotSpec.radius * 0.55, 0, Math.PI * 2);
        this.ctx.fill();

        [
            { x: 0, y: robotSpec.wheelOffset },
            { x: 0, y: -robotSpec.wheelOffset }
        ].forEach((wheel) => {
            const rotatedOffset = rotateLocalPoint(wheel.x, wheel.y, robot.theta);
            this.drawVehiclePolygon(
                {
                    x: robot.x + rotatedOffset.x,
                    y: robot.y + rotatedOffset.y
                },
                robotSpec.wheelLength,
                robotSpec.wheelWidth,
                robot.theta,
                '#020617',
                '#f8fafc'
            );
        });

        const nose = offsetPoint(
            { x: robot.x, y: robot.y },
            rotateLocalPoint(robotSpec.radius * 0.62, 0, robot.theta)
        );
        this.ctx.fillStyle = '#f8fafc';
        this.ctx.beginPath();
        this.ctx.arc(nose.x, nose.y, robotSpec.radius * 0.16, 0, Math.PI * 2);
        this.ctx.fill();

        this.drawArrowWorld(
            { x: robot.x, y: robot.y },
            {
                x: robot.x + Math.cos(robot.theta) * 0.58,
                y: robot.y + Math.sin(robot.theta) * 0.58
            },
            '#f8fafc',
            0.03
        );
    }

    drawVehiclePolygon(center, length, width, angle, fillStyle, strokeStyle) {
        const halfLength = length / 2;
        const halfWidth = width / 2;
        const corners = [
            offsetPoint(center, rotateLocalPoint(halfLength, halfWidth, angle)),
            offsetPoint(center, rotateLocalPoint(halfLength, -halfWidth, angle)),
            offsetPoint(center, rotateLocalPoint(-halfLength, -halfWidth, angle)),
            offsetPoint(center, rotateLocalPoint(-halfLength, halfWidth, angle))
        ];

        this.ctx.fillStyle = fillStyle;
        this.ctx.strokeStyle = strokeStyle;
        this.ctx.lineWidth = 0.028;
        this.ctx.beginPath();
        this.ctx.moveTo(corners[0].x, corners[0].y);
        for (const corner of corners.slice(1)) {
            this.ctx.lineTo(corner.x, corner.y);
        }
        this.ctx.closePath();
        this.ctx.fill();
        this.ctx.stroke();
    }

    drawPreview(preview) {
        if (!preview) {
            return;
        }
        this.beginWorldSpace();
        this.ctx.fillStyle = 'rgba(250, 204, 21, 0.18)';
        this.ctx.strokeStyle = '#facc15';
        this.ctx.lineWidth = 0.04;
        this.ctx.setLineDash([0.16, 0.12]);
        this.ctx.beginPath();
        this.ctx.arc(preview.center.x, preview.center.y, preview.radius, 0, Math.PI * 2);
        this.ctx.fill();
        this.ctx.stroke();
        this.ctx.setLineDash([]);

        this.drawArrowWorld(
            preview.center,
            {
                x: preview.center.x + preview.velocity[0],
                y: preview.center.y + preview.velocity[1]
            },
            '#fde047',
            0.03
        );

        if (preview.path && preview.path.length > 1) {
            this.ctx.strokeStyle = 'rgba(250, 204, 21, 0.36)';
            this.ctx.lineWidth = 0.03;
            this.ctx.setLineDash([0.12, 0.08]);
            this.ctx.beginPath();
            this.ctx.moveTo(preview.path[0].x, preview.path[0].y);
            for (const point of preview.path.slice(1)) {
                this.ctx.lineTo(point.x, point.y);
            }
            this.ctx.stroke();
            this.ctx.setLineDash([]);
        }
    }

    drawFailureMarker(snapshot) {
        if (!snapshot.failure) {
            return;
        }
        this.beginScreenSpace();
        const robotScreen = this.camera.worldToScreen(snapshot.robot, this.viewport);
        this.ctx.font = '700 34px "IBM Plex Mono", monospace';
        this.ctx.textAlign = 'center';
        this.ctx.fillStyle = '#ef4444';
        this.ctx.fillText('!', robotScreen.x, robotScreen.y - 28);
    }

    drawWorldLabels(snapshot) {
        this.beginScreenSpace();
        const isDiffCvar = snapshot.controllerMode === 'rl-diff-cvar';
        const isPlainRl = snapshot.controllerMode === 'rl-ppo-gnn';
        const isPolicyLoading = snapshot.controllerMode === 'policy-loading';
        const statusPillWidth = isDiffCvar ? 238 : isPolicyLoading ? 216 : 184;
        const x = 18;
        const y = 16;

        this.ctx.fillStyle = 'rgba(8, 15, 30, 0.72)';
        roundedRectPath(this.ctx, x, y, statusPillWidth, 36, 12);
        this.ctx.fill();

        this.ctx.fillStyle = snapshot.failure ? '#fca5a5' : '#e2e8f0';
        this.ctx.font = '600 12px "Space Grotesk", sans-serif';
        this.ctx.textAlign = 'left';
        const status = snapshot.failure
            ? 'COLLISION'
            : snapshot.paused
            ? 'PAUSED'
            : isPolicyLoading
            ? 'LOADING'
            : snapshot.status.toUpperCase();
        const controllerLabel = isDiffCvar
            ? 'RL GNN + CVAR'
            : isPlainRl
            ? 'RL GNN'
            : isPolicyLoading
            ? 'POLICY'
            : 'NOMINAL NAV';
        this.ctx.fillText(`${controllerLabel}  |  ${status}`, x + 14, y + 22);

        if (isDiffCvar) {
            const graph = this.getPolicyGraph(snapshot);
            const legendY = y + 54;
            const entries = [
                ['#a78bfa', `GNN graph (${Math.max(0, graph.nodes.length - 2)})`],
                ['#2dd4bf', 'QP safe envelope'],
                ['#facc15', 'learned nominal'],
                ['#fb7185', 'QP filtered'],
                ['#2dd4bf', 'β allowance .05 strict → .50 permissive']
            ];
            this.ctx.font = '500 11px "Space Grotesk", sans-serif';
            let legendX = x;
            for (const [color, label] of entries) {
                this.ctx.fillStyle = color;
                this.ctx.beginPath();
                this.ctx.arc(legendX + 5, legendY, 4, 0, Math.PI * 2);
                this.ctx.fill();
                this.ctx.fillStyle = '#cbd5e1';
                this.ctx.fillText(label, legendX + 14, legendY + 4);
                legendX += this.ctx.measureText(label).width + 32;
            }
        }
    }

    render(snapshot, uiState) {
        this.resize();
        this.clear();
        this.drawWorldBackdrop();
        this.drawTrail(snapshot.trail);
        this.drawLearnedSafetyRings(snapshot);
        this.drawPolicyGraphEdges(snapshot);
        this.drawOverlays(snapshot);
        this.drawObstacles(snapshot, uiState);
        this.drawGoal(snapshot.goal);
        this.drawRobot(snapshot);
        this.drawPolicyGraphNodes(snapshot);
        this.drawPolicyVectors(snapshot);
        this.drawAdaptiveRiskIndicators(snapshot);
        this.drawPreview(uiState.previewObstacle);
        this.drawFailureMarker(snapshot);
        this.drawWorldLabels(snapshot);
        return this.viewport;
    }
}
