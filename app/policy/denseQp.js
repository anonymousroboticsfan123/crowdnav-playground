const DEFAULT_PIVOT_TOLERANCE = 1e-14;

function assertFiniteArray(name, values, expectedLength) {
    if (values == null || typeof values.length !== 'number') {
        throw new TypeError(`${name} must be an array or typed array`);
    }
    if (values.length !== expectedLength) {
        throw new RangeError(`${name} must contain ${expectedLength} values; received ${values.length}`);
    }
    for (let index = 0; index < values.length; index += 1) {
        if (!Number.isFinite(Number(values[index]))) {
            throw new TypeError(`${name}[${index}] must be finite`);
        }
    }
}
function asFloat64(values) {
    return values instanceof Float64Array ? new Float64Array(values) : Float64Array.from(values);
}

function dot(left, right) {
    let value = 0;
    for (let index = 0; index < left.length; index += 1) {
        value += left[index] * right[index];
    }
    return value;
}

function norm(values) {
    return Math.sqrt(Math.max(0, dot(values, values)));
}

function matrixVector(matrix, rows, columns, vector) {
    const output = new Float64Array(rows);
    for (let row = 0; row < rows; row += 1) {
        let value = 0;
        const offset = row * columns;
        for (let column = 0; column < columns; column += 1) {
            value += matrix[offset + column] * vector[column];
        }
        output[row] = value;
    }
    return output;
}

function transposedMatrixVector(matrix, rows, columns, vector) {
    const output = new Float64Array(columns);
    for (let row = 0; row < rows; row += 1) {
        const scale = vector[row];
        const offset = row * columns;
        for (let column = 0; column < columns; column += 1) {
            output[column] += matrix[offset + column] * scale;
        }
    }
    return output;
}

function addVectors(...vectors) {
    const output = new Float64Array(vectors[0].length);
    for (const vector of vectors) {
        for (let index = 0; index < output.length; index += 1) {
            output[index] += vector[index];
        }
    }
    return output;
}

function subtractVectors(left, right) {
    const output = new Float64Array(left.length);
    for (let index = 0; index < output.length; index += 1) {
        output[index] = left[index] - right[index];
    }
    return output;
}

function luFactor(matrix, size, pivotTolerance = DEFAULT_PIVOT_TOLERANCE) {
    const lu = new Float64Array(matrix);
    const pivots = new Int32Array(size);

    for (let diagonal = 0; diagonal < size; diagonal += 1) {
        let pivotRow = diagonal;
        let pivotMagnitude = Math.abs(lu[diagonal * size + diagonal]);
        for (let row = diagonal + 1; row < size; row += 1) {
            const magnitude = Math.abs(lu[row * size + diagonal]);
            if (magnitude > pivotMagnitude) {
                pivotMagnitude = magnitude;
                pivotRow = row;
            }
        }
        if (!Number.isFinite(pivotMagnitude) || pivotMagnitude <= pivotTolerance) {
            throw new Error(`QP factorization is singular at column ${diagonal}`);
        }

        pivots[diagonal] = pivotRow;
        if (pivotRow !== diagonal) {
            for (let column = 0; column < size; column += 1) {
                const left = diagonal * size + column;
                const right = pivotRow * size + column;
                const temporary = lu[left];
                lu[left] = lu[right];
                lu[right] = temporary;
            }
        }

        const pivot = lu[diagonal * size + diagonal];
        for (let row = diagonal + 1; row < size; row += 1) {
            const lowerIndex = row * size + diagonal;
            lu[lowerIndex] /= pivot;
            const multiplier = lu[lowerIndex];
            for (let column = diagonal + 1; column < size; column += 1) {
                lu[row * size + column] -= multiplier * lu[diagonal * size + column];
            }
        }
    }

    return { lu, pivots, size };
}

function luSolve(factor, rightHandSide) {
    const { lu, pivots, size } = factor;
    const solution = new Float64Array(rightHandSide);

    for (let diagonal = 0; diagonal < size; diagonal += 1) {
        const pivotRow = pivots[diagonal];
        if (pivotRow !== diagonal) {
            const temporary = solution[diagonal];
            solution[diagonal] = solution[pivotRow];
            solution[pivotRow] = temporary;
        }
    }

    for (let row = 0; row < size; row += 1) {
        let value = solution[row];
        for (let column = 0; column < row; column += 1) {
            value -= lu[row * size + column] * solution[column];
        }
        solution[row] = value;
    }

    for (let row = size - 1; row >= 0; row -= 1) {
        let value = solution[row];
        for (let column = row + 1; column < size; column += 1) {
            value -= lu[row * size + column] * solution[column];
        }
        solution[row] = value / lu[row * size + row];
    }

    return solution;
}

function preFactorKkt(q, g, variableCount, inequalityCount) {
    const qFactor = luFactor(q, variableCount);
    const invQGt = new Float64Array(variableCount * inequalityCount);

    for (let inequality = 0; inequality < inequalityCount; inequality += 1) {
        const gRow = g.subarray(
            inequality * variableCount,
            (inequality + 1) * variableCount
        );
        const solved = luSolve(qFactor, gRow);
        for (let variable = 0; variable < variableCount; variable += 1) {
            invQGt[variable * inequalityCount + inequality] = solved[variable];
        }
    }

    const schurBase = new Float64Array(inequalityCount * inequalityCount);
    for (let row = 0; row < inequalityCount; row += 1) {
        for (let column = 0; column < inequalityCount; column += 1) {
            let value = 0;
            for (let variable = 0; variable < variableCount; variable += 1) {
                value += g[row * variableCount + variable]
                    * invQGt[variable * inequalityCount + column];
            }
            schurBase[row * inequalityCount + column] = value;
        }
    }

    return { qFactor, schurBase };
}

function factorSchur(kkt, diagonal, inequalityCount) {
    const schur = new Float64Array(kkt.schurBase);
    for (let index = 0; index < inequalityCount; index += 1) {
        schur[index * inequalityCount + index] += 1 / diagonal[index];
    }
    return luFactor(schur, inequalityCount);
}

function solveKktFactored(kkt, diagonal, g, schurFactor, rx, rs, rz) {
    const variableCount = rx.length;
    const inequalityCount = rs.length;
    const invQrx = luSolve(kkt.qFactor, rx);
    const gInvQrx = matrixVector(g, inequalityCount, variableCount, invQrx);
    const hInequality = new Float64Array(inequalityCount);
    for (let index = 0; index < inequalityCount; index += 1) {
        hInequality[index] = gInvQrx[index] + rs[index] / diagonal[index] - rz[index];
    }

    const negativeH = Float64Array.from(hInequality, (value) => -value);
    const dz = luSolve(schurFactor, negativeH);
    const gtDz = transposedMatrixVector(g, inequalityCount, variableCount, dz);
    const g1 = new Float64Array(variableCount);
    for (let index = 0; index < variableCount; index += 1) {
        g1[index] = -rx[index] - gtDz[index];
    }
    const dx = luSolve(kkt.qFactor, g1);
    const ds = new Float64Array(inequalityCount);
    for (let index = 0; index < inequalityCount; index += 1) {
        ds[index] = (-rs[index] - dz[index]) / diagonal[index];
    }
    return { dx, ds, dz };
}

function getStep(values, directions) {
    let step = Infinity;
    for (let index = 0; index < values.length; index += 1) {
        if (directions[index] < 0) {
            step = Math.min(step, -values[index] / directions[index]);
        }
    }
    return step;
}

function computeResiduals(q, p, g, h, x, s, z) {
    const variableCount = x.length;
    const inequalityCount = s.length;
    const qTx = transposedMatrixVector(q, variableCount, variableCount, x);
    const gtZ = transposedMatrixVector(g, inequalityCount, variableCount, z);
    const rx = addVectors(gtZ, qTx, p);
    const gx = matrixVector(g, inequalityCount, variableCount, x);
    const rz = new Float64Array(inequalityCount);
    let complementaritySum = 0;
    for (let index = 0; index < inequalityCount; index += 1) {
        rz[index] = gx[index] + s[index] - h[index];
        complementaritySum += s[index] * z[index];
    }
    const mu = Math.abs(complementaritySum / inequalityCount);
    const primalResidual = norm(rz);
    const dualResidual = norm(rx);
    return {
        rx,
        rz,
        mu,
        primalResidual,
        dualResidual,
        totalResidual: primalResidual + dualResidual + inequalityCount * mu
    };
}

function adjustStrictlyPositive(values) {
    let minimum = Infinity;
    for (const value of values) {
        minimum = Math.min(minimum, value);
    }
    if (minimum < 0) {
        const offset = -minimum + 1;
        for (let index = 0; index < values.length; index += 1) {
            values[index] += offset;
        }
    }
}

function allFinite(values) {
    for (const value of values) {
        if (!Number.isFinite(value)) {
            return false;
        }
    }
    return true;
}

/**
 * Solve a strictly-convex dense QP with inequalities only:
 *
 *     minimize 0.5 x' Q x + p' x
 *     subject to G x <= h
 *
 * This is a forward-only JavaScript port of the qpth-style predictor-corrector
 * primal-dual interior-point loop used by crowd_env. Every calculation is
 * carried out in Float64; no autograd or training state is involved.
 */
export function solveDenseInequalityQp({
    q,
    p,
    g,
    h,
    variableCount,
    inequalityCount,
    epsilon = 1e-12,
    notImprovedLimit = 3,
    maxIterations = 40
}) {
    if (!Number.isInteger(variableCount) || variableCount <= 0) {
        throw new RangeError('variableCount must be a positive integer');
    }
    if (!Number.isInteger(inequalityCount) || inequalityCount <= 0) {
        throw new RangeError('inequalityCount must be a positive integer');
    }
    if (!Number.isInteger(maxIterations) || maxIterations <= 0) {
        throw new RangeError('maxIterations must be a positive integer');
    }
    if (!Number.isInteger(notImprovedLimit) || notImprovedLimit <= 0) {
        throw new RangeError('notImprovedLimit must be a positive integer');
    }

    assertFiniteArray('q', q, variableCount * variableCount);
    assertFiniteArray('p', p, variableCount);
    assertFiniteArray('g', g, inequalityCount * variableCount);
    assertFiniteArray('h', h, inequalityCount);

    const q64 = asFloat64(q);
    const p64 = asFloat64(p);
    const g64 = asFloat64(g);
    const h64 = asFloat64(h);
    const kkt = preFactorKkt(q64, g64, variableCount, inequalityCount);

    const d0 = new Float64Array(inequalityCount);
    d0.fill(1);
    const initialSchur = factorSchur(kkt, d0, inequalityCount);
    const zeros = new Float64Array(inequalityCount);
    const negativeH = Float64Array.from(h64, (value) => -value);
    const initial = solveKktFactored(
        kkt,
        d0,
        g64,
        initialSchur,
        p64,
        zeros,
        negativeH
    );

    let x = initial.dx;
    let s = initial.ds;
    let z = initial.dz;
    adjustStrictlyPositive(s);
    adjustStrictlyPositive(z);

    let bestX = new Float64Array(x);
    let bestS = new Float64Array(s);
    let bestZ = new Float64Array(z);
    let bestResidual = Infinity;
    let notImproved = 0;
    let iterations = 0;
    let stopReason = 'max_iterations';

    for (let iteration = 0; iteration < maxIterations; iteration += 1) {
        iterations = iteration + 1;
        const residuals = computeResiduals(q64, p64, g64, h64, x, s, z);
        if (Number.isFinite(residuals.totalResidual) && residuals.totalResidual < bestResidual) {
            bestResidual = residuals.totalResidual;
            bestX = new Float64Array(x);
            bestS = new Float64Array(s);
            bestZ = new Float64Array(z);
            notImproved = 0;
        } else {
            notImproved += 1;
        }

        if (bestResidual < epsilon) {
            stopReason = 'epsilon';
            break;
        }
        if (notImproved === notImprovedLimit) {
            stopReason = 'not_improved';
            break;
        }
        if (residuals.mu > 1e32) {
            stopReason = 'complementarity_overflow';
            break;
        }

        const diagonal = new Float64Array(inequalityCount);
        for (let index = 0; index < inequalityCount; index += 1) {
            diagonal[index] = z[index] / s[index];
        }
        const schurFactor = factorSchur(kkt, diagonal, inequalityCount);
        const affine = solveKktFactored(
            kkt,
            diagonal,
            g64,
            schurFactor,
            residuals.rx,
            z,
            residuals.rz
        );
        const alphaAffine = Math.min(
            getStep(z, affine.dz),
            getStep(s, affine.ds),
            1
        );
        let numerator = 0;
        let denominator = 0;
        for (let index = 0; index < inequalityCount; index += 1) {
            numerator += (s[index] + alphaAffine * affine.ds[index])
                * (z[index] + alphaAffine * affine.dz[index]);
            denominator += s[index] * z[index];
        }
        const sigma = Math.pow(numerator / denominator, 3);
        const correctionRs = new Float64Array(inequalityCount);
        for (let index = 0; index < inequalityCount; index += 1) {
            correctionRs[index] = (
                -residuals.mu * sigma + affine.ds[index] * affine.dz[index]
            ) / s[index];
        }
        const correction = solveKktFactored(
            kkt,
            diagonal,
            g64,
            schurFactor,
            new Float64Array(variableCount),
            correctionRs,
            new Float64Array(inequalityCount)
        );
        const dx = new Float64Array(variableCount);
        const ds = new Float64Array(inequalityCount);
        const dz = new Float64Array(inequalityCount);
        for (let index = 0; index < variableCount; index += 1) {
            dx[index] = affine.dx[index] + correction.dx[index];
        }
        for (let index = 0; index < inequalityCount; index += 1) {
            ds[index] = affine.ds[index] + correction.ds[index];
            dz[index] = affine.dz[index] + correction.dz[index];
        }
        const alpha = Math.min(
            0.999 * Math.min(getStep(z, dz), getStep(s, ds)),
            1
        );
        for (let index = 0; index < variableCount; index += 1) {
            x[index] += alpha * dx[index];
        }
        for (let index = 0; index < inequalityCount; index += 1) {
            s[index] += alpha * ds[index];
            z[index] += alpha * dz[index];
        }
        if (!allFinite(x) || !allFinite(s) || !allFinite(z)) {
            stopReason = 'non_finite';
            break;
        }
    }

    const finalResiduals = computeResiduals(
        q64,
        p64,
        g64,
        h64,
        bestX,
        bestS,
        bestZ
    );
    return {
        solution: bestX,
        primalSlack: bestS,
        multipliers: bestZ,
        iterations,
        stopReason,
        converged: bestResidual < epsilon,
        bestResidual,
        primalResidual: finalResiduals.primalResidual,
        dualResidual: finalResiduals.dualResidual,
        complementarity: finalResiduals.mu
    };
}
