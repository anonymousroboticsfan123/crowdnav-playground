export const ROBOT_MODELS = {
    SINGLE_INTEGRATOR: 'single_integrator',
    UNICYCLE: 'unicycle'
};

export const PLAYGROUND_METHODS = {
    DIFF_CVAR_RL: 'diff_cvar_rl',
    RL: 'rl'
};

function createSingleIntegratorSpec() {
    return {
        model: ROBOT_MODELS.SINGLE_INTEGRATOR,
        label: 'Single Integrator',
        radius: 0.3,
        vMax: 1.5,
        goalTolerance: 0.3,
        goalMinDistance: 8.0
    };
}

function createUnicycleSpec() {
    return {
        model: ROBOT_MODELS.UNICYCLE,
        label: 'Unicycle',
        radius: 0.3,
        bodyWidth: 0.34,
        bodyLength: 0.38,
        wheelLength: 0.3,
        wheelWidth: 0.1,
        wheelOffset: 0.24,
        vMin: -1.5,
        vMax: 1.5,
        omegaMax: 1.57,
        goalTolerance: 0.6,
        goalMinDistance: 6.0
    };
}

export function createScenarioConfig() {
    const robotModels = {
        [ROBOT_MODELS.SINGLE_INTEGRATOR]: createSingleIntegratorSpec(),
        [ROBOT_MODELS.UNICYCLE]: createUnicycleSpec()
    };

    return {
        world: {
            width: 22,
            height: 15,
            dt: 0.1
        },
        start: {
            x: 1,
            y: 7.5,
            vx: 0,
            vy: 0,
            theta: 0,
            v: 0
        },
        startByModel: {
            [ROBOT_MODELS.SINGLE_INTEGRATOR]: {
                x: 1,
                y: 7.5,
                vx: 0,
                vy: 0,
                theta: 0,
                v: 0
            },
            [ROBOT_MODELS.UNICYCLE]: {
                x: 1,
                y: 7.5,
                vx: 0,
                vy: 0,
                theta: 0,
                v: 0
            }
        },
        goal: {
            x: 20,
            y: 7.5,
            theta: 0,
            samplingMargin: 0.6
        },
        defaultRobotModel: ROBOT_MODELS.UNICYCLE,
        defaultMethod: PLAYGROUND_METHODS.DIFF_CVAR_RL,
        robotModels,
        policy: {
            manifestUrls: {
                [PLAYGROUND_METHODS.DIFF_CVAR_RL]: {
                    [ROBOT_MODELS.SINGLE_INTEGRATOR]: './app/assets/models/crowdnav/single_integrator/policy.manifest.json',
                    [ROBOT_MODELS.UNICYCLE]: './app/assets/models/crowdnav/policy.manifest.json'
                },
                [PLAYGROUND_METHODS.RL]: {
                    [ROBOT_MODELS.SINGLE_INTEGRATOR]: './app/assets/models/crowdnav/ppo_gnn/single_integrator/policy.manifest.json',
                    [ROBOT_MODELS.UNICYCLE]: './app/assets/models/crowdnav/ppo_gnn/unicycle/policy.manifest.json'
                }
            },
            graphObstacleBudget: 20,
            qpObstacleCount: 3,
            controlPeriod: 0.1,
            visualizeGraph: true
        },
        nominal: {
            [ROBOT_MODELS.SINGLE_INTEGRATOR]: {
                goalGain: 0.8,
                speedLimit: 1.5
            },
            [ROBOT_MODELS.UNICYCLE]: {
                goalGain: 0.8,
                speedLimit: 1.5,
                turnGain: 2.5,
                turnRateLimit: 1.57
            }
        },
        obstacle: {
            defaultRadius: 0.4,
            speedMin: 0.5,
            speedCap: 1.5,
            launchVelocityScale: 0.35,
            staticDragThreshold: 0.18,
            randomCount: 20,
            protectedStartRadius: 1.5,
            protectedGoalRadius: 1.7,
            previewHorizon: 2.0,
            placementMargin: 0.25
        },
        camera: {
            minZoom: 1,
            maxZoom: 4,
            defaultZoom: 1,
            padding: 48,
            followLerp: 0.16
        },
        trail: {
            maxPoints: 220
        },
        palette: [
            '#38bdf8',
            '#f97316',
            '#a78bfa',
            '#22c55e',
            '#facc15',
            '#fb7185',
            '#2dd4bf',
            '#e879f9'
        ]
    };
}
