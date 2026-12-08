import { validateLut } from './lut.js';

const prefix = 'chroma:lut:v1:';
const lutBytes = 16 ** 3 * 3 * Float32Array.BYTES_PER_ELEMENT;
const encodedLength = Math.ceil(lutBytes / 3) * 4;

export function presetNames() {
  return Object.keys(localStorage)
    .filter(key => key.startsWith(prefix))
    .map(key => key.slice(prefix.length))
    .sort((a, b) => a.localeCompare(b));
}

export function savePreset(name, lut, strength) {
  validateLut(lut);
  const key = prefix + name;
  if (localStorage.getItem(key) !== null) throw new Error('A preset with that name already exists.');

  const bytes = new Uint8Array(lut.buffer, lut.byteOffset, lut.byteLength);
  let binary = '';
  for (const byte of bytes) binary += String.fromCharCode(byte);
  localStorage.setItem(key, JSON.stringify({ lut: btoa(binary), strength }));
}

export function readPreset(name) {
  const value = localStorage.getItem(prefix + name);
  if (value === null) throw new Error('That preset is no longer saved.');
  const { lut: encoded, strength } = JSON.parse(value);
  if (typeof encoded !== 'string' || encoded.length !== encodedLength ||
      !Number.isInteger(strength) || strength < 0 || strength > 100) {
    throw new Error('That preset has invalid data.');
  }
  const bytes = Uint8Array.from(atob(encoded), char => char.charCodeAt(0));
  const lut = new Float32Array(bytes.buffer);
  validateLut(lut);
  return { lut, strength };
}

export function removePreset(name) {
  localStorage.removeItem(prefix + name);
}
