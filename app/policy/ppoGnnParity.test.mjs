import assert from 'node:assert/strict';
import fs from 'node:fs';

import { PpoGnnActorPolicy } from './gnnActor.js';
import { PolicyWeights } from './weights.js';

const profiles = [
    {
        label: 'Unicycle',
        fixturePath: './tests/fixtures/ppo_gnn_one_step_unicycle.json',
        manifestPath: './app/assets/models/crowdnav/ppo_gnn/unicycle/policy.manifest.json',
        binaryPath: './app/assets/models/crowdnav/ppo_gnn/unicycle/policy.f32.bin'
    },
    {
        label: 'Single Integrator',
        fixturePath: './tests/fixtures/ppo_gnn_one_step_single_integrator.json',
        manifestPath: './app/assets/models/crowdnav/ppo_gnn/single_integrator/policy.manifest.json',
        binaryPath: './app/assets/models/crowdnav/ppo_gnn/single_integrator/policy.f32.bin'
    }
];

function frameToScene(frame) {
    return {
        robot: {
            x: 0,
            y: 0,
            vx: frame[2],
            vy: frame[3],
            theta: frame[4],
            radius: frame[5]
        },
        goal: { x: -frame[0], y: -frame[1] },
        obstacles: Array.from({ length: 20 }, (_, index) => {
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
        })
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

for (const profile of profiles) {
    const fixture = JSON.parse(fs.readFileSync(profile.fixturePath, 'utf8'));
    const manifest = JSON.parse(fs.readFileSync(profile.manifestPath, 'utf8'));
    const binary = fs.readFileSync(profile.binaryPath);
    const actor = new PpoGnnActorPolicy(new PolicyWeights(manifest, binary));
    const scenes = fixture.input.frames.map(frameToScene);
    const output = actor.infer(scenes);
    const actorAtol = fixture.tolerances.actorAbsolute;
    const actorRtol = fixture.tolerances.actorRelative;
    const errors = {
        latent: closeArray(output.robotLatent, fixture.expected.robotLatent, actorAtol, actorRtol),
        mean: closeArray(output.policyMean, fixture.expected.policyMean, actorAtol, actorRtol),
        action: closeArray(
            output.action,
            fixture.expected.finalAction,
            fixture.tolerances.finalActionAbsolute
        )
    };

    assert.equal(manifest.config.modelType, 'ppo_gnn');
    assert.equal(manifest.config.robotType, fixture.model.robotType);
    console.log(`✓ ${profile.label} PPO-GNN action matches native JAX`);
    console.log(
        `  max errors — latent ${errors.latent.toExponential(2)}, `
        + `mean ${errors.mean.toExponential(2)}, action ${errors.action.toExponential(2)}`
    );
}
