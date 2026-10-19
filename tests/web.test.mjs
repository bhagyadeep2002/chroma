import test from 'node:test';
import assert from 'node:assert/strict';
import { cubeText, formatTime, identityLut, validateLut } from '../web/lut.js';

test('cube ordering is red, green, blue and preserves boundary colors', () => {
  const rows = cubeText(identityLut()).trim().split('\n');
  assert.equal(rows.length, 4100);
  assert.equal(rows[4], '0.0000000 0.0000000 0.0000000');
  assert.equal(rows[5], '0.0666667 0.0000000 0.0000000');
  assert.equal(rows[20], '0.0000000 0.0666667 0.0000000');
  assert.equal(rows[260], '0.0000000 0.0000000 0.0666667');
  assert.equal(rows.at(-1), '1.0000000 1.0000000 1.0000000');
});

test('zero intensity exports identity rather than the generated look', () => {
  assert.equal(cubeText(new Float32Array(4096 * 3), 0), cubeText(identityLut()));
});

test('reject incomplete, non-finite, or out-of-range model outputs', () => {
  assert.throws(() => validateLut(new Float32Array(3)));
  const lut = identityLut(); lut[0] = NaN;
  assert.throws(() => validateLut(lut));
  lut[0] = -0.1; assert.throws(() => validateLut(lut));
});

test('time formatting supports unloaded and long clips', () => {
  assert.equal(formatTime(NaN), '00:00');
  assert.equal(formatTime(65.9), '01:05');
});
