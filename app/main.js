import { PLAYGROUND_METHODS, ROBOT_MODELS, createScenarioConfig } from './config.js';
import { GroundCase } from './cases/groundCase.js';
import { loadPolicyRuntime } from './policy/runtime.js';

const config = createScenarioConfig();
const canvas = document.getElementById('playgroundCanvas');
const groundCase = new GroundCase(canvas, config);

const policyReady = Promise.all(Object.entries(config.policy.manifestUrls).flatMap(
    ([method, robotManifests]) => Object.entries(robotManifests).map(async ([robotModel, manifestUrl]) => {
        try {
            const runtime = await loadPolicyRuntime(manifestUrl, {
                graphObstacleBudget: config.policy.graphObstacleBudget
            });
            if (runtime.robotType !== robotModel) {
                throw new Error(
                    `Policy type ${runtime.robotType} does not match requested model ${robotModel}`
                );
            }
            groundCase.simulation.setPolicyController(method, robotModel, runtime);
            return [method, robotModel, runtime];
        } catch (error) {
            console.error(`[policy load: ${method}/${robotModel}]`, error);
            groundCase.simulation.setPolicyError(method, robotModel, error);
            return [method, robotModel, null];
        }
    })
)).then((entries) => Object.fromEntries(Object.values(PLAYGROUND_METHODS).map((method) => [
    method,
    Object.fromEntries(entries
        .filter(([entryMethod]) => entryMethod === method)
        .map(([, robotModel, runtime]) => [robotModel, runtime]))
])));

const elements = {
    obstacleCount: document.getElementById('obstacleCount'),
    zoomStatus: document.getElementById('zoomStatus'),
    pauseBtn: document.getElementById('pauseBtn'),
    failureOverlay: document.getElementById('failureOverlay'),
    failureTitle: document.getElementById('failureTitle'),
    failureMessage: document.getElementById('failureMessage'),
    randomizeBtn: document.getElementById('randomizeBtn'),
    clearBtn: document.getElementById('clearBtn'),
    resetCameraBtn: document.getElementById('resetCameraBtn'),
    controllerParamsPanel: document.getElementById('controllerParamsPanel'),
    controllerParamsToggle: document.getElementById('controllerParamsToggle'),
    controllerParamsBody: document.getElementById('controllerParamsBody'),
    envParamsToggle: document.getElementById('envParamsToggle'),
    envParamsBody: document.getElementById('envParamsBody'),
    statsGrid: document.getElementById('statsGrid'),
    modeHint: document.getElementById('modeHint'),
    playgroundPicker: document.getElementById('playgroundPicker'),
    playgroundMenuBtn: document.getElementById('playgroundMenuBtn'),
    playgroundMenu: document.getElementById('playgroundMenu'),
    playgroundCaret: document.getElementById('playgroundCaret'),
    playgroundMethodLabel: document.getElementById('playgroundMethodLabel'),
    primaryModeBtn: document.getElementById('primaryModeBtn'),
    addModeBtn: document.getElementById('addModeBtn'),
    removeModeBtn: document.getElementById('removeModeBtn'),
    siGoalGain: document.getElementById('siGoalGain'),
    siGoalGainValue: document.getElementById('siGoalGainValue'),
    siSpeedLimit: document.getElementById('siSpeedLimit'),
    siSpeedLimitValue: document.getElementById('siSpeedLimitValue'),
    uniGoalGain: document.getElementById('uniGoalGain'),
    uniGoalGainValue: document.getElementById('uniGoalGainValue'),
    uniSpeedLimit: document.getElementById('uniSpeedLimit'),
    uniSpeedLimitValue: document.getElementById('uniSpeedLimitValue'),
    uniTurnGain: document.getElementById('uniTurnGain'),
    uniTurnGainValue: document.getElementById('uniTurnGainValue'),
    uniTurnRateLimit: document.getElementById('uniTurnRateLimit'),
    uniTurnRateLimitValue: document.getElementById('uniTurnRateLimitValue'),
    speedCap: document.getElementById('speedCap'),
    speedCapValue: document.getElementById('speedCapValue'),
    randomCount: document.getElementById('randomCount'),
    randomCountValue: document.getElementById('randomCountValue')
};

function updateRobotButtons(robotModel) {
    document.querySelectorAll('[data-robot-model]').forEach((button) => {
        const isActive = button.dataset.robotModel === robotModel;
        button.classList.toggle('active', isActive);
        button.setAttribute('aria-selected', String(isActive));
    });
}

function updateMethodUi(method) {
    const isRl = method === PLAYGROUND_METHODS.RL;
    const methodLabel = isRl ? 'RL' : 'Diff-CVaR-RL';
    elements.playgroundMethodLabel.textContent = methodLabel;
    document.title = `${methodLabel} Playground`;
    document.querySelectorAll('[data-playground-method]').forEach((button) => {
        const isActive = button.dataset.playgroundMethod === method;
        button.classList.toggle('active', isActive);
        button.setAttribute('aria-selected', String(isActive));
    });

    elements.controllerParamsToggle.hidden = isRl;
    elements.controllerParamsPanel.classList.toggle('camera-only', isRl);
    elements.controllerParamsBody.hidden = isRl
        || elements.controllerParamsToggle.getAttribute('aria-expanded') !== 'true';
}

function updateModeButtons() {
    [elements.primaryModeBtn, elements.addModeBtn, elements.removeModeBtn].forEach((button) => {
        button.classList.toggle('active', button.dataset.mode === groundCase.interaction.mode);
    });
    elements.modeHint.textContent = groundCase.getModeHint();
}

function updatePanelVisibility(robotModel) {
    document.querySelectorAll('[data-model-panel]').forEach((panel) => {
        panel.hidden = panel.dataset.modelPanel !== robotModel;
    });
}

function updateDiagnostics(snapshot) {
    const robot = snapshot.robot;
    const controller = snapshot.controller;
    const goalDistance = Math.hypot(snapshot.goal.x - robot.x, snapshot.goal.y - robot.y);
    const nearest = controller.nearestObstacleDistance == null
        ? 'none'
        : `${controller.nearestObstacleDistance.toFixed(2)} m`;
    const isUnicycle = snapshot.robotModel === ROBOT_MODELS.UNICYCLE;
    const isDiffCvar = snapshot.controllerMode === 'rl-diff-cvar';
    const isPpoGnn = snapshot.controllerMode === 'rl-ppo-gnn';
    const isPolicyLoading = snapshot.controllerMode === 'policy-loading';
    const controlLabel = isUnicycle ? 'Control (v, ω)' : 'Control (vx, vy)';
    const controlValue = controller.solve.u.map((value) => value.toFixed(2)).join(', ');
    const items = [
        ['Controller', isDiffCvar
            ? 'RL GNN + Diff-CVaR'
            : isPpoGnn
            ? 'RL GNN'
            : isPolicyLoading
            ? 'Loading Policy…'
            : isUnicycle
            ? 'Nominal Unicycle'
            : 'Nominal Single Integrator'],
        ['Time', `${snapshot.time.toFixed(2)} s`],
        ['Position', `${robot.x.toFixed(2)}, ${robot.y.toFixed(2)}`],
        [isUnicycle ? 'Heading' : 'Velocity', isUnicycle
            ? `${(robot.theta * 180 / Math.PI).toFixed(1)}°`
            : `${robot.vx.toFixed(2)}, ${robot.vy.toFixed(2)}`],
        ['Speed', `${robot.v.toFixed(2)} m/s`],
        ['Goal Dist', `${goalDistance.toFixed(2)} m`],
        [controlLabel, controlValue],
        ['Nearest Clear.', nearest]
    ];

    items.push(['Policy', snapshot.policyState.status === 'ready'
        ? 'weights loaded'
        : snapshot.policyState.status]);
    if (snapshot.policyState.status === 'error') {
        items.push(['Policy Error', snapshot.policyState.message]);
    }
    if (isDiffCvar) {
        const graphCount = controller.policy?.graphObstacleCount ?? 0;
        const totalCount = snapshot.obstacles.length;
        const edgeCount = controller.policy?.graphDirectedEdgeCount ?? 0;
        const nominal = controller.nominal.uRef.map((value) => value.toFixed(2)).join(', ');
        const rawControl = controller.solve.rawPolicyControl
            ?.map((value) => value.toFixed(2)).join(', ') ?? '—';
        const qpCount = controller.qp?.selectedObstacleIds?.length ?? 0;
        items.push(
            ['GNN Graph', `${graphCount}/${totalCount} obs · ${edgeCount} edges`],
            ['RL Nominal xy', nominal],
            [isUnicycle ? 'QP Raw (v, ω)' : 'QP Raw (vx, vy)', rawControl],
            ['QP Constraints', `${qpCount} active · slack ${controller.solve.slack.toFixed(3)}`],
            ['Inference', controller.solve.solveMs == null
                ? '—'
                : `${controller.solve.solveMs.toFixed(1)} ms`]
        );
    }
    if (isPpoGnn) {
        const policy = controller.policy ?? {};
        const graphCount = policy.graphObstacleCount ?? 0;
        const totalCount = snapshot.obstacles.length;
        const edgeCount = policy.graphDirectedEdgeCount ?? 0;
        const nominal = controller.nominal.uRef.map((value) => value.toFixed(2)).join(', ');
        items.push(
            ['GNN Graph', `${graphCount}/${totalCount} obs · ${edgeCount} edges`],
            ['RL Nominal xy', nominal],
            ['Inference', controller.solve.solveMs == null
                ? '—'
                : `${controller.solve.solveMs.toFixed(1)} ms`]
        );
    }

    elements.statsGrid.innerHTML = items.map(([label, value]) => `
        <article class="stat-card">
            <div class="stat-label">${label}</div>
            <div class="stat-value">${value}</div>
        </article>
    `).join('');
}

function syncControls(snapshot) {
    const params = snapshot.controlParams;
    if (snapshot.robotModel === ROBOT_MODELS.UNICYCLE) {
        elements.uniGoalGain.value = params.goalGain.toFixed(2);
        elements.uniSpeedLimit.value = params.speedLimit.toFixed(2);
        elements.uniTurnGain.value = params.turnGain.toFixed(2);
        elements.uniTurnRateLimit.value = params.turnRateLimit.toFixed(2);
        elements.uniGoalGainValue.textContent = params.goalGain.toFixed(2);
        elements.uniSpeedLimitValue.textContent = `${params.speedLimit.toFixed(2)} m/s`;
        elements.uniTurnGainValue.textContent = params.turnGain.toFixed(2);
        elements.uniTurnRateLimitValue.textContent = `${params.turnRateLimit.toFixed(2)} rad/s`;
    } else {
        elements.siGoalGain.value = params.goalGain.toFixed(2);
        elements.siSpeedLimit.value = params.speedLimit.toFixed(2);
        elements.siGoalGainValue.textContent = params.goalGain.toFixed(2);
        elements.siSpeedLimitValue.textContent = `${params.speedLimit.toFixed(2)} m/s`;
    }

    elements.speedCap.value = snapshot.obstacleSpeedCap.toFixed(2);
    elements.randomCount.value = `${snapshot.randomObstacleCount}`;
    elements.speedCapValue.textContent = `${snapshot.obstacleSpeedCap.toFixed(2)} m/s`;
    elements.randomCountValue.textContent = `${snapshot.randomObstacleCount}`;
}

function updateUi() {
    const snapshot = groundCase.getSnapshot();
    window.__lastSnapshot = snapshot;
    elements.pauseBtn.textContent = snapshot.paused ? 'Resume' : 'Pause';
    elements.failureOverlay.hidden = !snapshot.failure;
    if (snapshot.failure) {
        elements.failureTitle.textContent = snapshot.failure.reason === 'collision' ? 'Collision' : 'Stopped';
        elements.failureMessage.textContent = snapshot.failure.details;
    }
    elements.obstacleCount.textContent = `Obstacles: ${snapshot.obstacles.length}`;
    elements.zoomStatus.textContent = `Zoom: ${groundCase.camera.zoom.toFixed(2)}x`;
    updateRobotButtons(snapshot.robotModel);
    updateMethodUi(snapshot.method);
    updateModeButtons();
    updatePanelVisibility(snapshot.robotModel);
    updateDiagnostics(snapshot);
    syncControls(snapshot);
}

function activateRobotModel(robotModel) {
    groundCase.setRobotModel(robotModel);
    updateUi();
}

function activateMethod(method) {
    groundCase.setMethod(method);
    closePlaygroundMenu();
    updateUi();
}

function closePlaygroundMenu() {
    elements.playgroundPicker.classList.remove('open');
    elements.playgroundMenuBtn.setAttribute('aria-expanded', 'false');
}

function togglePlaygroundMenu(forceOpen) {
    const shouldOpen = forceOpen ?? !elements.playgroundPicker.classList.contains('open');
    elements.playgroundPicker.classList.toggle('open', shouldOpen);
    elements.playgroundMenuBtn.setAttribute('aria-expanded', String(shouldOpen));
}

function updatePlaygroundCaret(event = null) {
    if (!event) {
        elements.playgroundCaret.style.transform = 'rotate(0deg)';
        return;
    }
    const rect = elements.playgroundCaret.getBoundingClientRect();
    const centerX = rect.left + rect.width / 2;
    const centerY = rect.top + rect.height / 2;
    const angle = Math.atan2(event.clientY - centerY, event.clientX - centerX);
    elements.playgroundCaret.style.transform = `rotate(${angle}rad)`;
}

function wirePanelToggle(button, body) {
    button.addEventListener('click', () => {
        const expand = body.hidden;
        body.hidden = !expand;
        button.setAttribute('aria-expanded', String(expand));
    });
}

function wireRange(input, handler) {
    input.addEventListener('input', (event) => {
        handler(Number.parseFloat(event.target.value));
        updateUi();
    });
}

canvas.addEventListener('contextmenu', (event) => event.preventDefault());
canvas.addEventListener('pointerdown', (event) => groundCase.handlePointerDown(event));
canvas.addEventListener('pointermove', (event) => groundCase.handlePointerMove(event));
canvas.addEventListener('pointerup', (event) => groundCase.handlePointerUp(event));
canvas.addEventListener('pointercancel', (event) => groundCase.handlePointerUp(event));
canvas.addEventListener('pointerleave', () => groundCase.handlePointerLeave());
canvas.addEventListener('wheel', (event) => {
    event.preventDefault();
    groundCase.handleWheel(event);
}, { passive: false });

[elements.primaryModeBtn, elements.addModeBtn, elements.removeModeBtn].forEach((button) => {
    button.addEventListener('click', () => {
        groundCase.setMode(button.dataset.mode);
        updateUi();
    });
});

document.querySelectorAll('[data-robot-model]').forEach((button) => {
    button.addEventListener('click', () => activateRobotModel(button.dataset.robotModel));
});

document.querySelectorAll('[data-playground-method]').forEach((button) => {
    button.addEventListener('click', () => activateMethod(button.dataset.playgroundMethod));
});

elements.playgroundMenuBtn.addEventListener('click', () => togglePlaygroundMenu());
document.addEventListener('pointerdown', (event) => {
    if (!elements.playgroundPicker.contains(event.target)) {
        closePlaygroundMenu();
    }
});
document.addEventListener('keydown', (event) => {
    if (event.key === 'Escape') {
        closePlaygroundMenu();
    }
});
document.addEventListener('pointermove', (event) => updatePlaygroundCaret(event));
document.addEventListener('pointerleave', () => updatePlaygroundCaret());

elements.randomizeBtn.addEventListener('click', () => {
    groundCase.randomizeScene();
    updateUi();
});
elements.clearBtn.addEventListener('click', () => {
    groundCase.clearScene();
    updateUi();
});
elements.pauseBtn.addEventListener('click', () => {
    groundCase.togglePaused();
    updateUi();
});
elements.resetCameraBtn.addEventListener('click', () => groundCase.resetView());
elements.failureOverlay.addEventListener('click', () => {
    groundCase.simulation.resetVehicle();
    updateUi();
});

wirePanelToggle(elements.controllerParamsToggle, elements.controllerParamsBody);
wirePanelToggle(elements.envParamsToggle, elements.envParamsBody);

wireRange(elements.siGoalGain, (value) => groundCase.setControlParam('goalGain', value));
wireRange(elements.siSpeedLimit, (value) => groundCase.setControlParam('speedLimit', value));
wireRange(elements.uniGoalGain, (value) => groundCase.setControlParam('goalGain', value));
wireRange(elements.uniSpeedLimit, (value) => groundCase.setControlParam('speedLimit', value));
wireRange(elements.uniTurnGain, (value) => groundCase.setControlParam('turnGain', value));
wireRange(elements.uniTurnRateLimit, (value) => groundCase.setControlParam('turnRateLimit', value));
wireRange(elements.speedCap, (value) => groundCase.setSpeedCap(value));
elements.randomCount.addEventListener('input', (event) => {
    groundCase.setRandomCount(Number.parseInt(event.target.value, 10));
    groundCase.randomizeScene();
    updateUi();
});

window.__playgroundDebug = {
    getGroundCase: () => groundCase,
    getSnapshot: () => groundCase.getSnapshot(),
    activateRobotModel,
    activateMethod,
    policyReady,
    stepFrames: (count = 1) => {
        const steps = Math.max(1, Math.floor(count));
        for (let index = 0; index < steps; index += 1) {
            groundCase.step(performance.now());
        }
        groundCase.render();
        updateUi();
        return groundCase.getSnapshot();
    },
    forceRender: () => {
        groundCase.render();
        updateUi();
    }
};

let lastTime = performance.now();
let accumulator = 0;

function frame(now) {
    try {
        const deltaSeconds = Math.min(0.1, (now - lastTime) / 1000);
        lastTime = now;
        accumulator += deltaSeconds;
        while (accumulator >= config.world.dt) {
            groundCase.step(now);
            accumulator -= config.world.dt;
        }
        groundCase.render();
        updateUi();
    } catch (error) {
        console.error('[frame]', error);
        accumulator = 0;
    }
    requestAnimationFrame(frame);
}

updateUi();
requestAnimationFrame(frame);
