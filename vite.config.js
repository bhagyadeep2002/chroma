import { defineConfig } from 'vite';
import { createReadStream } from 'node:fs';
import { resolve } from 'node:path';

// Keep the version-matched WASM runtime local rather than embedding a second
// copy in the JS bundle. The predev/prebuild script copies it into public/.
export default defineConfig({
  resolve: { conditions: ['onnxruntime-web-use-extern-wasm', 'module', 'browser', 'development|production'] },
  // Keep LibRaw's worker URL relative to the package in development.
  optimizeDeps: { exclude: ['libraw-wasm'] },
  plugins: [{
    name: 'local-ort-runtime',
    configureServer(server) {
      // ORT dynamically imports its Emscripten module. Serve it before Vite's
      // source transform, which rejects imports from public/ in development.
      server.middlewares.use((request, response, next) => {
        const path = request.url?.split('?')[0];
        const name = path?.slice('/runtime/'.length);
        if (!path?.startsWith('/runtime/') || !['ort-wasm-simd-threaded.asyncify.mjs', 'ort-wasm-simd-threaded.asyncify.wasm'].includes(name)) return next();
        response.setHeader('Content-Type', name.endsWith('.wasm') ? 'application/wasm' : 'application/javascript');
        const stream = createReadStream(resolve('public/runtime', name));
        stream.on('error', () => { response.statusCode = 404; response.end(); });
        stream.pipe(response);
      });
    },
  }],
});
