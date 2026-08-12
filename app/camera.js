import { clamp, lerp } from './math.js';

export class Camera2D {
    constructor(config) {
        this.world = config.world;
        this.settings = config.camera;
        this.zoom = this.settings.defaultZoom;
        this.center = {
            x: this.world.width / 2,
            y: this.world.height / 2
        };
    }

    getBaseScale(viewport) {
        const width = Math.max(1, viewport.width - this.settings.padding * 2);
        const height = Math.max(1, viewport.height - this.settings.padding * 2);
        return Math.min(width / this.world.width, height / this.world.height);
    }

    getScale(viewport) {
        return this.getBaseScale(viewport) * this.zoom;
    }

    clampCenterInsideWorld(viewport) {
        const scale = this.getScale(viewport);
        const halfWidth = viewport.width / (2 * scale);
        const halfHeight = viewport.height / (2 * scale);

        if (halfWidth * 2 >= this.world.width) {
            this.center.x = this.world.width / 2;
        } else {
            this.center.x = clamp(this.center.x, halfWidth, this.world.width - halfWidth);
        }

        if (halfHeight * 2 >= this.world.height) {
            this.center.y = this.world.height / 2;
        } else {
            this.center.y = clamp(this.center.y, halfHeight, this.world.height - halfHeight);
        }
    }

    getTransform(viewport) {
        const scale = this.getScale(viewport);
        const tx = viewport.width / 2 - this.center.x * scale;
        const ty = viewport.height / 2 + this.center.y * scale;
        return { scale, tx, ty };
    }

    worldToScreen(point, viewport) {
        const transform = this.getTransform(viewport);
        return {
            x: transform.tx + point.x * transform.scale,
            y: transform.ty - point.y * transform.scale
        };
    }

    screenToWorld(point, viewport) {
        const transform = this.getTransform(viewport);
        return {
            x: (point.x - transform.tx) / transform.scale,
            y: (transform.ty - point.y) / transform.scale
        };
    }

    zoomByFactorAtScreenPoint(zoomFactor, screenPoint, viewport) {
        const before = this.screenToWorld(screenPoint, viewport);
        this.zoom = clamp(this.zoom * zoomFactor, this.settings.minZoom, this.settings.maxZoom);
        this.clampCenterInsideWorld(viewport);
        const after = this.screenToWorld(screenPoint, viewport);
        this.center.x += before.x - after.x;
        this.center.y += before.y - after.y;
        this.clampCenterInsideWorld(viewport);
    }

    zoomAtScreenPoint(deltaY, screenPoint, viewport) {
        const zoomFactor = deltaY < 0 ? 1.12 : 1 / 1.12;
        this.zoomByFactorAtScreenPoint(zoomFactor, screenPoint, viewport);
    }

    panByScreenDelta(dx, dy, viewport) {
        const scale = this.getScale(viewport);
        this.center.x -= dx / scale;
        this.center.y += dy / scale;
        this.clampCenterInsideWorld(viewport);
    }

    reset(viewport) {
        this.zoom = this.settings.defaultZoom;
        this.center = {
            x: this.world.width / 2,
            y: this.world.height / 2
        };
        this.clampCenterInsideWorld(viewport);
    }

    updateFollow(viewport, target, isUserPanning = false) {
        if (!target || isUserPanning) {
            return;
        }
        const isOutsideWorld = (
            target.x < 0
            || target.x > this.world.width
            || target.y < 0
            || target.y > this.world.height
        );
        if (this.zoom > 1.02 || isOutsideWorld) {
            this.center.x = lerp(this.center.x, target.x, this.settings.followLerp);
            this.center.y = lerp(this.center.y, target.y, this.settings.followLerp);
            return;
        }
        this.center.x = lerp(this.center.x, this.world.width / 2, this.settings.followLerp);
        this.center.y = lerp(this.center.y, this.world.height / 2, this.settings.followLerp);
        this.clampCenterInsideWorld(viewport);
    }
}
