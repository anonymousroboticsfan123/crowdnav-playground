import assert from 'node:assert/strict';
import fs from 'node:fs';

import {
    solveDiffCvarSingleIntegrator,
    solveDiffCvarUnicycle
} from './diffCvarQp.js';
import { GnnActorPolicy } from './gnnActor.js';
import { PolicyWeights } from './weights.js';

const profiles = [
    {
        label: 'Unicycle',
        fixturePath: './tests/fixtures/crowdnav_policy_one_step.json',
        manifestPath: './app/assets/models/crowdnav/policy.manifest.json',
        binaryPath: './app/assets/models/crowdnav/policy.f32.bin',
        solveQp: solveDiffCvarUnicycle
    },
    {
        label: 'Single Integrator',
        fixturePath: './tests/fixtures/crowdnav_policy_one_step_single_integrator.json',
        manifestPath: './app/assets/models/crowdnav/single_integrator/policy.manifest.json',
        binaryPath: './app/assets/models/crowdnav/single_integrator/policy.f32.bin',
        solveQp: solveDiffCvarSingleIntegrator
    }
];

function frameToScene(frame) {
    const robot = {
        x: 0,
        y: 0,
        vx: frame[2],
        vy: frame[3],
        theta: frame[4],
        radius: frame[5]
    };
    const obstacles = Array.from({ length: 20 }, (_, index) => {
        const offset = 6 + index * 6;
        return {
            id: `obstacle-${index}`,
            x: -frame[offset],
            y: -frame[offset + 1],
            vx: frame[offset + 2],
            vy: frame[offset + 3],
            radius: frame[offset + 4],
            active: frame[offset + 5] > 0.5
        };
    });
    return {
        robot,
        goal: { x: -frame[0], y: -frame[1] },
        obstacles
    };
}

function closeArray(actual, expected, absoluteTolerance, relativeTolerance = 0) {
    assert.equal(actual.length, expected.length);
    let maximumError = 0;
    for (let index = 0; index < actual.length; index += 1) {
        const error = Math.abs(actual[index] - expected[index]);
        const tolerance = absoluteTolerance + relativeTolerance * Math.abs(expected[index]);
        maximumError = Math.max(maximumError, error);
        assert.ok(
            error <= tolerance,
            `index ${index}: ${actual[index]} differs from ${expected[index]} by ${error} (tolerance ${tolerance})`
        );
    }
    return maximumError;
}

function verifyProfile(profile) {
    const fixture = JSON.parse(fs.readFileSync(profile.fixturePath, 'utf8'));
    const manifest = JSON.parse(fs.readFileSync(profile.manifestPath, 'utf8'));
    const binary = fs.readFileSync(profile.binaryPath);
    assert.equal(manifest.config.robotType, fixture.model.robotType);

    const actor = new GnnActorPolicy(new PolicyWeights(manifest, binary), {
        maxObstacles: 20
    });
    const scenes = fixture.input.frames.map(frameToScene);
    const output = actor.infer(actor.createGraph(scenes, { maxObstacles: 20 }));
    const actorAtol = fixture.tolerances.actorAbsolute;
    const actorRtol = fixture.tolerances.actorRelative;

    const errors = {
        latent: closeArray(
            output.robotLatent,
            fixture.expected.robotLatent,
            actorAtol,
            actorRtol
        ),
        nominalBody: closeArray(
            output.nominalBodyVelocity,
            fixture.expected.nominalBody,
            actorAtol,
            actorRtol
        ),
        nominalWorld: closeArray(
            output.nominalWorldVelocity,
            fixture.expected.nominalWorld,
            actorAtol,
            actorRtol
        ),
        beta: closeArray(output.beta, fixture.expected.betaAll, actorAtol, actorRtol),
        rSafe: closeArray(output.rSafe, fixture.expected.rSafeAll, actorAtol, actorRtol)
    };

    const current = scenes.at(-1);
    const qp = profile.solveQp({
        robot: current.robot,
        nominalWorldVelocity: output.nominalWorldVelocity,
        obstacles: output.learnedObstacles,
        beta: output.betaById,
        rSafe: output.rSafeById,
        config: {
            topK: manifest.config.qpTopK,
            alpha: manifest.config.alpha,
            lookaheadDistance: manifest.config.lookaheadDistance,
            gmmLateralRatio: manifest.config.gmmLateralRatio,
            gmmWeights: manifest.config.gmmWeights,
            gmmVariances: manifest.config.gmmVariances,
            slackWeight: manifest.config.qpSlackWeight,
            actionLow: manifest.config.actionLow,
            actionHigh: manifest.config.actionHigh,
            qpMaxIterations: manifest.config.qpMaxIterations,
            qpEpsilon: manifest.config.qpEpsilon,
            qpNotImprovedLimit: manifest.config.qpNotImprovedLimit
        }
    });

    assert.deepEqual(
        qp.selectedObstacleIds.map((id) => Number(String(id).split('-').at(-1))),
        fixture.expected.qpTopKIds
    );
    errors.qp = closeArray(
        qp.rawPolicyControl,
        fixture.expected.qpPolicyAction,
        fixture.tolerances.qpAbsolute
    );
    errors.final = closeArray(
        qp.executedAction,
        fixture.expected.finalAction,
        fixture.tolerances.finalActionAbsolute
    );

    console.log(`✓ ${profile.label} actor and Diff-CVaR action match native JAX`);
    console.log(
        `  max errors — latent ${errors.latent.toExponential(2)}, `
        + `nominal body ${errors.nominalBody.toExponential(2)}, `
        + `nominal world ${errors.nominalWorld.toExponential(2)}, `
        + `beta ${errors.beta.toExponential(2)}, rSafe ${errors.rSafe.toExponential(2)}, `
        + `QP ${errors.qp.toExponential(2)}, final ${errors.final.toExponential(2)}`
    );
}

for (const profile of profiles) {
    verifyProfile(profile);
}
