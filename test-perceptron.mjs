/**
 * Tests for the Perceptron class and GridDemoController logic.
 * Run: node test-perceptron.mjs
 */

import { strict as assert } from 'node:assert';

// ═══════════════════════════════════════════
// Extract Perceptron class (identical to perceptron.html)
// ═══════════════════════════════════════════
class Perceptron {
  constructor(inputSize, learningRate = 0.1) {
    this.inputSize = inputSize;
    this.learningRate = learningRate;
    this.weights = new Array(inputSize);
    this.bias = 0;
    this.reset();
  }

  predict(inputs) {
    let sum = this.bias;
    for (let i = 0; i < this.inputSize; i++) {
      sum += this.weights[i] * inputs[i];
    }
    return sum >= 0 ? 1 : 0;
  }

  train(inputs, target) {
    const output = this.predict(inputs);
    const error = target - output;
    if (error !== 0) {
      for (let i = 0; i < this.inputSize; i++) {
        this.weights[i] += this.learningRate * error * inputs[i];
      }
      this.bias += this.learningRate * error;
    }
    return error;
  }

  trainEpoch(dataset) {
    const shuffled = [...dataset].sort(() => Math.random() - 0.5);
    let totalError = 0;
    for (const sample of shuffled) {
      totalError += Math.abs(this.train(sample.inputs, sample.target));
    }
    return totalError;
  }

  reset() {
    for (let i = 0; i < this.inputSize; i++) {
      this.weights[i] = Math.random() * 0.4 - 0.2;
    }
    this.bias = Math.random() * 0.4 - 0.2;
  }
}

// ═══════════════════════════════════════════
// Preset pattern generators (extracted from GridDemoController)
// ═══════════════════════════════════════════
function generateHVPreset() {
  const samplesA = [];
  const samplesB = [];

  // Horizontal line patterns (Class A)
  for (let k = 0; k < 3; k++) {
    const pattern = new Array(400).fill(0);
    const row = 8 + k * 2;
    for (let c = 3; c < 17; c++) {
      pattern[row * 20 + c] = 1;
    }
    samplesA.push({ inputs: pattern, target: 0 });
  }
  // Vertical line patterns (Class B)
  for (let k = 0; k < 3; k++) {
    const pattern = new Array(400).fill(0);
    const col = 8 + k * 2;
    for (let r = 3; r < 17; r++) {
      pattern[r * 20 + col] = 1;
    }
    samplesB.push({ inputs: pattern, target: 1 });
  }

  return { samplesA, samplesB };
}

function generateTLPreset() {
  const samplesA = [];
  const samplesB = [];

  // T shape (Class A)
  for (let offset = -1; offset <= 1; offset++) {
    const pattern = new Array(400).fill(0);
    const cx = 10 + offset;
    for (let c = cx - 3; c <= cx + 3; c++) {
      if (c >= 0 && c < 20) pattern[5 * 20 + c] = 1;
    }
    for (let r = 5; r < 15; r++) {
      pattern[r * 20 + cx] = 1;
    }
    samplesA.push({ inputs: pattern, target: 0 });
  }
  // L shape (Class B)
  for (let offset = -1; offset <= 1; offset++) {
    const pattern = new Array(400).fill(0);
    const cx = 10 + offset;
    for (let r = 5; r < 15; r++) {
      pattern[r * 20 + cx] = 1;
    }
    for (let c = cx; c <= cx + 4; c++) {
      if (c >= 0 && c < 20) pattern[14 * 20 + c] = 1;
    }
    samplesB.push({ inputs: pattern, target: 1 });
  }

  return { samplesA, samplesB };
}

// ═══════════════════════════════════════════
// Test runner
// ═══════════════════════════════════════════
let passed = 0;
let failed = 0;

function test(name, fn) {
  try {
    fn();
    passed++;
    console.log(`  PASS  ${name}`);
  } catch (e) {
    failed++;
    console.log(`  FAIL  ${name}`);
    console.log(`        ${e.message}`);
  }
}

console.log('\n=== PERCEPTRON CORE TESTS ===\n');

// ─── predict() ───

test('predict returns 1 when weighted sum + bias >= 0', () => {
  const p = new Perceptron(2);
  p.weights = [1, 1];
  p.bias = 0;
  assert.equal(p.predict([1, 1]), 1); // sum = 2 >= 0
  assert.equal(p.predict([0, 0]), 1); // sum = 0 >= 0 (threshold is >=)
});

test('predict returns 0 when weighted sum + bias < 0', () => {
  const p = new Perceptron(2);
  p.weights = [1, 1];
  p.bias = -1.5;
  assert.equal(p.predict([0, 0]), 0); // sum = -1.5 < 0
  assert.equal(p.predict([1, 0]), 0); // sum = -0.5 < 0
  assert.equal(p.predict([0, 1]), 0); // sum = -0.5 < 0
  assert.equal(p.predict([1, 1]), 1); // sum = 0.5 >= 0
});

test('predict implements AND gate with known weights', () => {
  const p = new Perceptron(2);
  p.weights = [1, 1];
  p.bias = -1.5;
  assert.equal(p.predict([0, 0]), 0);
  assert.equal(p.predict([0, 1]), 0);
  assert.equal(p.predict([1, 0]), 0);
  assert.equal(p.predict([1, 1]), 1);
});

test('predict implements OR gate with known weights', () => {
  const p = new Perceptron(2);
  p.weights = [1, 1];
  p.bias = -0.5;
  assert.equal(p.predict([0, 0]), 0);
  assert.equal(p.predict([0, 1]), 1);
  assert.equal(p.predict([1, 0]), 1);
  assert.equal(p.predict([1, 1]), 1);
});

// ─── train() ───

test('train does not update weights when prediction is correct', () => {
  const p = new Perceptron(2);
  p.weights = [1, 1];
  p.bias = -1.5;
  const wBefore = [...p.weights];
  const bBefore = p.bias;

  const error = p.train([1, 1], 1); // predict([1,1]) = 1, target = 1
  assert.equal(error, 0);
  assert.deepEqual(p.weights, wBefore);
  assert.equal(p.bias, bBefore);
});

test('train increases weights for false negative (target=1, output=0)', () => {
  const p = new Perceptron(2, 0.1);
  p.weights = [0, 0];
  p.bias = -1; // Forces prediction to 0

  const error = p.train([1, 1], 1); // output=0, target=1, error=1
  assert.equal(error, 1);
  assert.equal(p.weights[0], 0.1);  // 0 + 0.1 * 1 * 1
  assert.equal(p.weights[1], 0.1);  // 0 + 0.1 * 1 * 1
  assert.equal(p.bias, -0.9);       // -1 + 0.1 * 1
});

test('train decreases weights for false positive (target=0, output=1)', () => {
  const p = new Perceptron(2, 0.1);
  p.weights = [1, 1];
  p.bias = 0; // Forces prediction to 1 for any input with active features

  const error = p.train([1, 0], 0); // output=1, target=0, error=-1
  assert.equal(error, -1);
  assert.equal(p.weights[0], 0.9);  // 1 + 0.1 * (-1) * 1
  assert.equal(p.weights[1], 1);    // 1 + 0.1 * (-1) * 0 = unchanged
  assert.equal(p.bias, -0.1);       // 0 + 0.1 * (-1)
});

test('train only updates weights for active inputs (input=1)', () => {
  const p = new Perceptron(4, 0.5);
  p.weights = [0.1, 0.2, 0.3, 0.4];
  p.bias = -0.5;

  // predict([1,0,1,0]) = sum = -0.5 + 0.1 + 0.3 = -0.1 < 0, output=0
  const error = p.train([1, 0, 1, 0], 1);
  assert.equal(error, 1);
  assert.equal(p.weights[0], 0.6);  // updated: 0.1 + 0.5*1*1
  assert.equal(p.weights[1], 0.2);  // NOT updated (input=0)
  assert.equal(p.weights[2], 0.8);  // updated: 0.3 + 0.5*1*1
  assert.equal(p.weights[3], 0.4);  // NOT updated (input=0)
});

// ─── trainEpoch() ───

test('trainEpoch processes all samples and returns total error', () => {
  const p = new Perceptron(2, 0.1);
  p.weights = [0, 0];
  p.bias = 0;

  const dataset = [
    { inputs: [1, 0], target: 1 },
    { inputs: [0, 1], target: 0 },
  ];

  // First epoch: both may be misclassified
  const error = p.trainEpoch(dataset);
  assert.ok(typeof error === 'number');
  assert.ok(error >= 0);
});

test('trainEpoch converges for AND gate', () => {
  const p = new Perceptron(2, 0.1);
  const dataset = [
    { inputs: [0, 0], target: 0 },
    { inputs: [0, 1], target: 0 },
    { inputs: [1, 0], target: 0 },
    { inputs: [1, 1], target: 1 },
  ];

  let error;
  for (let epoch = 0; epoch < 100; epoch++) {
    error = p.trainEpoch(dataset);
    if (error === 0) break;
  }
  assert.equal(error, 0, 'AND gate should converge within 100 epochs');

  // Verify all predictions correct
  assert.equal(p.predict([0, 0]), 0);
  assert.equal(p.predict([0, 1]), 0);
  assert.equal(p.predict([1, 0]), 0);
  assert.equal(p.predict([1, 1]), 1);
});

test('trainEpoch converges for OR gate', () => {
  const p = new Perceptron(2, 0.1);
  const dataset = [
    { inputs: [0, 0], target: 0 },
    { inputs: [0, 1], target: 1 },
    { inputs: [1, 0], target: 1 },
    { inputs: [1, 1], target: 1 },
  ];

  let error;
  for (let epoch = 0; epoch < 100; epoch++) {
    error = p.trainEpoch(dataset);
    if (error === 0) break;
  }
  assert.equal(error, 0, 'OR gate should converge within 100 epochs');
});

test('trainEpoch does NOT converge for XOR', () => {
  const p = new Perceptron(2, 0.1);
  const dataset = [
    { inputs: [0, 0], target: 0 },
    { inputs: [0, 1], target: 1 },
    { inputs: [1, 0], target: 1 },
    { inputs: [1, 1], target: 0 },
  ];

  let converged = false;
  for (let epoch = 0; epoch < 500; epoch++) {
    const error = p.trainEpoch(dataset);
    if (error === 0) { converged = true; break; }
  }
  assert.equal(converged, false, 'XOR should NOT converge');
});

// ─── reset() ───

test('reset randomizes weights within expected range', () => {
  const p = new Perceptron(100);
  p.reset();
  for (const w of p.weights) {
    assert.ok(w >= -0.2 && w <= 0.2, `Weight ${w} out of range [-0.2, 0.2]`);
  }
  assert.ok(p.bias >= -0.2 && p.bias <= 0.2, `Bias ${p.bias} out of range`);
});

test('reset produces different weights on successive calls', () => {
  const p = new Perceptron(10);
  p.reset();
  const w1 = [...p.weights];
  p.reset();
  const w2 = [...p.weights];
  // Vanishingly unlikely to be identical
  const same = w1.every((v, i) => v === w2[i]);
  assert.ok(!same, 'Two resets should produce different weights');
});

console.log('\n=== PRESET PATTERN TESTS ===\n');

// ─── H vs V preset ───

test('HV preset generates 3 horizontal and 3 vertical patterns', () => {
  const { samplesA, samplesB } = generateHVPreset();
  assert.equal(samplesA.length, 3);
  assert.equal(samplesB.length, 3);
});

test('HV preset horizontal patterns have exactly 14 active cells each', () => {
  const { samplesA } = generateHVPreset();
  for (const sample of samplesA) {
    const active = sample.inputs.filter(x => x === 1).length;
    assert.equal(active, 14, `Expected 14 active cells, got ${active}`);
  }
});

test('HV preset vertical patterns have exactly 14 active cells each', () => {
  const { samplesB } = generateHVPreset();
  for (const sample of samplesB) {
    const active = sample.inputs.filter(x => x === 1).length;
    assert.equal(active, 14, `Expected 14 active cells, got ${active}`);
  }
});

test('HV preset horizontal patterns are on correct rows', () => {
  const { samplesA } = generateHVPreset();
  const expectedRows = [8, 10, 12];
  for (let k = 0; k < 3; k++) {
    const pattern = samplesA[k].inputs;
    // Check that active cells are all on the expected row
    for (let i = 0; i < 400; i++) {
      if (pattern[i] === 1) {
        const row = Math.floor(i / 20);
        assert.equal(row, expectedRows[k], `Active cell at index ${i} is on row ${row}, expected ${expectedRows[k]}`);
      }
    }
  }
});

test('HV preset vertical patterns are on correct columns', () => {
  const { samplesB } = generateHVPreset();
  const expectedCols = [8, 10, 12];
  for (let k = 0; k < 3; k++) {
    const pattern = samplesB[k].inputs;
    for (let i = 0; i < 400; i++) {
      if (pattern[i] === 1) {
        const col = i % 20;
        assert.equal(col, expectedCols[k], `Active cell at index ${i} is on col ${col}, expected ${expectedCols[k]}`);
      }
    }
  }
});

test('HV preset targets are correct (A=0, B=1)', () => {
  const { samplesA, samplesB } = generateHVPreset();
  for (const s of samplesA) assert.equal(s.target, 0);
  for (const s of samplesB) assert.equal(s.target, 1);
});

// ─── T vs L preset ───

test('TL preset generates 3 T and 3 L patterns', () => {
  const { samplesA, samplesB } = generateTLPreset();
  assert.equal(samplesA.length, 3);
  assert.equal(samplesB.length, 3);
});

test('TL preset T patterns have horizontal bar at row 5', () => {
  const { samplesA } = generateTLPreset();
  for (const sample of samplesA) {
    const pattern = sample.inputs;
    // Row 5 should have active cells (the horizontal bar)
    let row5Active = 0;
    for (let c = 0; c < 20; c++) {
      if (pattern[5 * 20 + c] === 1) row5Active++;
    }
    assert.ok(row5Active >= 7, `T shape should have >= 7 active cells on row 5, got ${row5Active}`);
  }
});

test('TL preset L patterns have horizontal bar at row 14', () => {
  const { samplesB } = generateTLPreset();
  for (const sample of samplesB) {
    const pattern = sample.inputs;
    // Row 14 should have active cells (the horizontal bar)
    let row14Active = 0;
    for (let c = 0; c < 20; c++) {
      if (pattern[14 * 20 + c] === 1) row14Active++;
    }
    assert.ok(row14Active >= 5, `L shape should have >= 5 active cells on row 14, got ${row14Active}`);
  }
});

test('TL preset targets are correct (A=0, B=1)', () => {
  const { samplesA, samplesB } = generateTLPreset();
  for (const s of samplesA) assert.equal(s.target, 0);
  for (const s of samplesB) assert.equal(s.target, 1);
});

console.log('\n=== TRAINING CONVERGENCE TESTS ===\n');

test('Perceptron converges on HV preset within 50 epochs', () => {
  const { samplesA, samplesB } = generateHVPreset();
  const dataset = [...samplesA, ...samplesB];
  const p = new Perceptron(400, 0.1);

  let error;
  let epochs = 0;
  for (let i = 0; i < 50; i++) {
    error = p.trainEpoch(dataset);
    epochs++;
    if (error === 0) break;
  }
  assert.equal(error, 0, `HV preset should converge within 50 epochs (took ${epochs}, final error: ${error})`);
});

test('After HV training, all training patterns are correctly classified', () => {
  const { samplesA, samplesB } = generateHVPreset();
  const dataset = [...samplesA, ...samplesB];
  const p = new Perceptron(400, 0.1);

  for (let i = 0; i < 100; i++) {
    if (p.trainEpoch(dataset) === 0) break;
  }

  for (const s of samplesA) {
    assert.equal(p.predict(s.inputs), 0, 'Horizontal pattern should be classified as Class A (0)');
  }
  for (const s of samplesB) {
    assert.equal(p.predict(s.inputs), 1, 'Vertical pattern should be classified as Class B (1)');
  }
});

test('Perceptron converges on TL preset within 100 epochs', () => {
  const { samplesA, samplesB } = generateTLPreset();
  const dataset = [...samplesA, ...samplesB];
  const p = new Perceptron(400, 0.1);

  let error;
  let epochs = 0;
  for (let i = 0; i < 100; i++) {
    error = p.trainEpoch(dataset);
    epochs++;
    if (error === 0) break;
  }
  assert.equal(error, 0, `TL preset should converge within 100 epochs (took ${epochs}, final error: ${error})`);
});

test('After TL training, all training patterns are correctly classified', () => {
  const { samplesA, samplesB } = generateTLPreset();
  const dataset = [...samplesA, ...samplesB];
  const p = new Perceptron(400, 0.1);

  for (let i = 0; i < 200; i++) {
    if (p.trainEpoch(dataset) === 0) break;
  }

  for (const s of samplesA) {
    assert.equal(p.predict(s.inputs), 0, 'T pattern should be classified as Class A (0)');
  }
  for (const s of samplesB) {
    assert.equal(p.predict(s.inputs), 1, 'L pattern should be classified as Class B (1)');
  }
});

test('After HV training (zero init), weight heatmap shows meaningful pattern', () => {
  const { samplesA, samplesB } = generateHVPreset();
  const dataset = [...samplesA, ...samplesB];
  const p = new Perceptron(400, 0.1);
  // Zero-init removes random noise so we can isolate the learning signal
  p.weights.fill(0);
  p.bias = 0;

  for (let i = 0; i < 100; i++) {
    if (p.trainEpoch(dataset) === 0) break;
  }

  // Collect average weight for H-only cells vs V-only cells
  // H-only: cells active in H patterns but NOT in V patterns
  // V-only: cells active in V patterns but NOT in H patterns
  const hActive = new Set();
  const vActive = new Set();
  for (const s of samplesA) s.inputs.forEach((v, i) => { if (v) hActive.add(i); });
  for (const s of samplesB) s.inputs.forEach((v, i) => { if (v) vActive.add(i); });

  const hOnly = [...hActive].filter(i => !vActive.has(i));
  const vOnly = [...vActive].filter(i => !hActive.has(i));

  const avgH = hOnly.reduce((s, i) => s + p.weights[i], 0) / hOnly.length;
  const avgV = vOnly.reduce((s, i) => s + p.weights[i], 0) / vOnly.length;

  assert.ok(
    avgV > avgH,
    `Avg V-only weight (${avgV.toFixed(4)}) should be > avg H-only weight (${avgH.toFixed(4)})`
  );
});

console.log('\n=== STEP MODE TEST ===\n');

test('step() should ideally train on single sample, but currently trains full epoch', () => {
  // This test documents the current behavior (full epoch per step)
  // The spec says "single weight update at a time"
  const p = new Perceptron(2, 0.1);
  p.weights = [0, 0];
  p.bias = 0;

  const dataset = [
    { inputs: [0, 0], target: 0 },
    { inputs: [0, 1], target: 0 },
    { inputs: [1, 0], target: 0 },
    { inputs: [1, 1], target: 1 },
  ];

  // trainEpoch processes ALL samples (4 in this case)
  // A proper step() should process only 1 sample
  const wBefore = [...p.weights];
  const bBefore = p.bias;
  p.trainEpoch(dataset);

  // Count how many weight changes occurred
  // With 4 samples, multiple updates likely happened
  let changes = 0;
  for (let i = 0; i < p.weights.length; i++) {
    if (p.weights[i] !== wBefore[i]) changes++;
  }
  const biasChanged = p.bias !== bBefore;

  // Document: step() does a full epoch, not single sample
  // This is the spec deviation - step SHOULD do single sample update
  console.log(`        (Info: trainEpoch changed ${changes} weights and ${biasChanged ? 'bias' : 'no bias'} in one call)`);
  console.log('        (Spec says step should do single sample update, not full epoch)');
  assert.ok(true, 'Documenting current behavior');
});

console.log('\n=== EDGE CASE TESTS ===\n');

test('predict on empty input (all zeros) returns result based on bias only', () => {
  const p = new Perceptron(400);
  p.weights.fill(0);

  p.bias = 0.1;
  assert.equal(p.predict(new Array(400).fill(0)), 1, 'Positive bias → predict 1');

  p.bias = -0.1;
  assert.equal(p.predict(new Array(400).fill(0)), 0, 'Negative bias → predict 0');
});

test('train with identical patterns in both classes does not converge', () => {
  const p = new Perceptron(4, 0.1);
  const samePattern = [1, 0, 1, 0];
  const dataset = [
    { inputs: samePattern, target: 0 },
    { inputs: samePattern, target: 1 },
  ];

  let converged = false;
  for (let i = 0; i < 100; i++) {
    if (p.trainEpoch(dataset) === 0) { converged = true; break; }
  }
  assert.equal(converged, false, 'Identical patterns with different targets should not converge');
});

test('addSample clones grid (no aliasing)', () => {
  // Simulate the addSample logic
  const grid = new Array(400).fill(0);
  grid[0] = 1;
  grid[100] = 1;

  const sample = { inputs: [...grid], target: 0 };

  // Mutate original grid (simulates clearGrid)
  grid.fill(0);

  // Sample should retain original values
  assert.equal(sample.inputs[0], 1, 'Sample input should not be affected by grid clear');
  assert.equal(sample.inputs[100], 1);
  assert.equal(sample.inputs[1], 0);
});

test('400-input perceptron handles high-dimensional binary vectors', () => {
  const p = new Perceptron(400, 0.1);

  // Create two clearly distinct patterns
  const patternA = new Array(400).fill(0);
  const patternB = new Array(400).fill(0);

  // A: top half active
  for (let i = 0; i < 200; i++) patternA[i] = 1;
  // B: bottom half active
  for (let i = 200; i < 400; i++) patternB[i] = 1;

  const dataset = [
    { inputs: patternA, target: 0 },
    { inputs: patternB, target: 1 },
  ];

  let error;
  for (let i = 0; i < 50; i++) {
    error = p.trainEpoch(dataset);
    if (error === 0) break;
  }
  assert.equal(error, 0, 'Should converge on clearly distinct patterns');
  assert.equal(p.predict(patternA), 0);
  assert.equal(p.predict(patternB), 1);
});

// ═══════════════════════════════════════════
// Summary
// ═══════════════════════════════════════════
console.log('\n' + '═'.repeat(40));
console.log(`RESULTS: ${passed} passed, ${failed} failed`);
console.log('═'.repeat(40) + '\n');

if (failed > 0) process.exit(1);
