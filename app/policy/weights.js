const FLOAT32_BYTES = Float32Array.BYTES_PER_ELEMENT;

function canonicalTensorName(name) {
    return String(name)
        .trim()
        .replace(/\[(\d+)\]/g, '.$1')
        .replace(/[\\/]+/g, '.')
        .replace(/\.+/g, '.')
        .replace(/^\.+|\.+$/g, '');
}

function tensorAliases(name) {
    const canonical = canonicalTensorName(name);
    const aliases = new Set([canonical]);
    if (canonical.startsWith('params.')) {
        aliases.add(canonical.slice('params.'.length));
    }
    return aliases;
}

function product(shape) {
    return shape.reduce((value, dimension) => value * dimension, 1);
}

function asArrayBuffer(binary) {
    if (binary instanceof ArrayBuffer) {
        return binary;
    }
    if (ArrayBuffer.isView(binary)) {
        return binary.buffer.slice(binary.byteOffset, binary.byteOffset + binary.byteLength);
    }
    throw new TypeError('Policy weights must be supplied as an ArrayBuffer or typed-array view.');
}

function isLittleEndianHost() {
    const bytes = new Uint8Array(4);
    new Uint32Array(bytes.buffer)[0] = 0x01020304;
    return bytes[0] === 0x04;
}

function decodeFloat32(buffer, byteOffset, elementCount, byteOrder) {
    if (byteOrder === 'little' && isLittleEndianHost() && byteOffset % FLOAT32_BYTES === 0) {
        return new Float32Array(buffer, byteOffset, elementCount);
    }
    if (byteOrder === 'big' && !isLittleEndianHost() && byteOffset % FLOAT32_BYTES === 0) {
        return new Float32Array(buffer, byteOffset, elementCount);
    }

    const output = new Float32Array(elementCount);
    const view = new DataView(buffer, byteOffset, elementCount * FLOAT32_BYTES);
    const littleEndian = byteOrder !== 'big';
    for (let index = 0; index < elementCount; index += 1) {
        output[index] = view.getFloat32(index * FLOAT32_BYTES, littleEndian);
    }
    return output;
}

function normalizeTensorRecords(manifest) {
    if (Array.isArray(manifest.tensors)) {
        return manifest.tensors;
    }
    if (manifest.tensors && typeof manifest.tensors === 'object') {
        return Object.entries(manifest.tensors).map(([name, value]) => ({ name, ...value }));
    }
    throw new Error('Policy manifest must contain a tensors array or object.');
}

async function sha256Hex(buffer) {
    const cryptoApi = globalThis.crypto?.subtle;
    if (!cryptoApi) {
        return null;
    }
    const digest = await cryptoApi.digest('SHA-256', buffer);
    return Array.from(new Uint8Array(digest), (value) => value.toString(16).padStart(2, '0')).join('');
}

function resolveBinaryUrl(manifest, manifestUrl, responseUrl, override) {
    if (override) {
        return override;
    }
    const relative = manifest.binary ?? manifest.weightsFile ?? manifest.binaryUrl;
    if (!relative) {
        throw new Error('Policy manifest does not specify a binary weight file.');
    }
    const base = responseUrl || manifestUrl;
    try {
        return new URL(relative, base).href;
    } catch {
        const slash = String(base).lastIndexOf('/');
        return slash >= 0 ? `${String(base).slice(0, slash + 1)}${relative}` : relative;
    }
}

/**
 * Read-only tensor registry backed directly by the downloaded policy ArrayBuffer.
 */
export class PolicyWeights {
    constructor(manifest, binary) {
        if (!manifest || typeof manifest !== 'object') {
            throw new TypeError('Policy manifest must be an object.');
        }
        this.manifest = manifest;
        this.config = Object.freeze({ ...(manifest.config ?? {}) });
        this.source = Object.freeze({ ...(manifest.source ?? {}) });
        this.buffer = asArrayBuffer(binary);
        this.byteOrder = manifest.byteOrder ?? 'little';
        this.tensorMap = new Map();
        this.tensors = [];

        if (Number.isFinite(manifest.byteLength) && this.buffer.byteLength !== manifest.byteLength) {
            throw new Error(
                `Policy binary has ${this.buffer.byteLength} bytes; manifest requires ${manifest.byteLength}.`
            );
        }

        for (const record of normalizeTensorRecords(manifest)) {
            const tensor = this.#readTensor(record);
            if (this.tensorMap.has(tensor.name)) {
                throw new Error(`Duplicate policy tensor: ${tensor.name}`);
            }
            this.tensors.push(tensor);
            for (const alias of tensorAliases(tensor.name)) {
                this.tensorMap.set(alias, tensor);
            }
        }

        if (Number.isFinite(manifest.tensorCount) && this.tensors.length !== manifest.tensorCount) {
            throw new Error(
                `Policy manifest declares ${manifest.tensorCount} tensors but contains ${this.tensors.length}.`
            );
        }
    }

    #readTensor(record) {
        const name = canonicalTensorName(record.name);
        const shape = Array.from(record.shape ?? [], Number);
        if (!name || shape.some((dimension) => !Number.isInteger(dimension) || dimension < 0)) {
            throw new Error(`Invalid tensor record: ${JSON.stringify(record)}`);
        }
        const dtype = String(record.dtype ?? 'float32').toLowerCase();
        if (!['float32', 'f32', '<f4'].includes(dtype)) {
            throw new Error(`Unsupported dtype "${record.dtype}" for ${name}; expected float32.`);
        }
        const elementCount = Number(record.elementCount ?? product(shape));
        const byteOffset = Number(record.byteOffset ?? record.offset ?? 0);
        const byteLength = Number(record.byteLength ?? elementCount * FLOAT32_BYTES);
        if (elementCount !== product(shape)) {
            throw new Error(`Tensor ${name} elementCount does not match shape ${shape.join('x')}.`);
        }
        if (byteLength !== elementCount * FLOAT32_BYTES) {
            throw new Error(`Tensor ${name} byteLength is inconsistent with float32 data.`);
        }
        if (
            !Number.isInteger(byteOffset)
            || byteOffset < 0
            || byteOffset + byteLength > this.buffer.byteLength
        ) {
            throw new Error(`Tensor ${name} points outside the policy binary.`);
        }

        return Object.freeze({
            name,
            shape: Object.freeze(shape),
            dtype: 'float32',
            byteOffset,
            byteLength,
            size: elementCount,
            data: decodeFloat32(this.buffer, byteOffset, elementCount, this.byteOrder)
        });
    }

    hasTensor(name) {
        for (const alias of tensorAliases(name)) {
            if (this.tensorMap.has(alias)) {
                return true;
            }
        }
        return false;
    }

    getTensor(...names) {
        const requested = names.flat();
        for (const name of requested) {
            for (const alias of tensorAliases(name)) {
                const tensor = this.tensorMap.get(alias);
                if (tensor) {
                    return tensor;
                }
            }
        }
        throw new Error(`Policy tensor not found: ${requested.join(' or ')}`);
    }

    get names() {
        return this.tensors.map((tensor) => tensor.name);
    }
}

/**
 * Fetch a JSON manifest and its referenced float32 binary.
 */
export async function loadPolicyWeights(
    manifestUrl,
    {
        binaryUrl,
        fetchImpl = globalThis.fetch,
        verifyHash = true,
        signal
    } = {}
) {
    if (typeof fetchImpl !== 'function') {
        throw new Error('No fetch implementation is available for loading policy weights.');
    }
    const manifestResponse = await fetchImpl(manifestUrl, { signal });
    if (!manifestResponse.ok) {
        throw new Error(`Unable to load policy manifest (${manifestResponse.status} ${manifestResponse.statusText}).`);
    }
    const manifest = await manifestResponse.json();
    const resolvedBinaryUrl = resolveBinaryUrl(
        manifest,
        manifestUrl,
        manifestResponse.url,
        binaryUrl
    );
    const binaryResponse = await fetchImpl(resolvedBinaryUrl, { signal });
    if (!binaryResponse.ok) {
        throw new Error(`Unable to load policy binary (${binaryResponse.status} ${binaryResponse.statusText}).`);
    }
    const binary = await binaryResponse.arrayBuffer();

    if (verifyHash && manifest.sha256) {
        const actualHash = await sha256Hex(binary);
        if (actualHash && actualHash.toLowerCase() !== String(manifest.sha256).toLowerCase()) {
            throw new Error(`Policy binary checksum mismatch: received ${actualHash}.`);
        }
    }

    return new PolicyWeights(manifest, binary);
}
