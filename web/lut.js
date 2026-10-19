export function identityLut(size = 16) {
  const table = new Float32Array(size ** 3 * 3);
  let i = 0;
  for (let b = 0; b < size; b++) for (let g = 0; g < size; g++) for (let r = 0; r < size; r++) {
    table[i++] = r / (size - 1); table[i++] = g / (size - 1); table[i++] = b / (size - 1);
  }
  return table;
}

export function validateLut(table, size = 16) {
  if (table.length !== size ** 3 * 3 || !table.every(value => Number.isFinite(value) && value >= 0 && value <= 1)) {
    throw new Error('The model returned an invalid color table.');
  }
}

export function cubeText(table, strength = 1, size = 16) {
  validateLut(table, size);
  const identity = identityLut(size);
  const lines = ['TITLE "Chroma Compact LUT"', `LUT_3D_SIZE ${size}`, 'DOMAIN_MIN 0 0 0', 'DOMAIN_MAX 1 1 1'];
  for (let i = 0; i < table.length; i += 3) {
    lines.push([0, 1, 2].map(c => (identity[i + c] + strength * (table[i + c] - identity[i + c])).toFixed(7)).join(' '));
  }
  return lines.join('\n') + '\n';
}

export function imageTensor(image, size = 128) {
  const canvas = document.createElement('canvas');
  canvas.width = canvas.height = size;
  const context = canvas.getContext('2d', { willReadFrequently: true });
  context.drawImage(image, 0, 0, size, size);
  const pixels = context.getImageData(0, 0, size, size).data;
  const plane = size * size;
  const tensor = new Float32Array(plane * 3);
  for (let i = 0; i < plane; i++) for (let c = 0; c < 3; c++) tensor[c * plane + i] = pixels[i * 4 + c] / 255;
  return tensor;
}

export function formatTime(seconds) {
  if (!Number.isFinite(seconds)) return '00:00';
  return `${Math.floor(seconds / 60).toString().padStart(2, '0')}:${Math.floor(seconds % 60).toString().padStart(2, '0')}`;
}
