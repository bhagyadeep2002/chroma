import { copyFile, mkdir, rm } from 'node:fs/promises';
await mkdir('public/runtime', { recursive: true });
for (const suffix of ['mjs', 'wasm']) await rm(`public/runtime/ort-wasm-simd-threaded.jsep.${suffix}`, { force: true });
for (const filename of ['ort-wasm-simd-threaded.asyncify.wasm', 'ort-wasm-simd-threaded.asyncify.mjs']) {
  await copyFile(`node_modules/onnxruntime-web/dist/${filename}`, `public/runtime/${filename}`);
}
