import * as ort from 'onnxruntime-web/webgpu';
import './style.css';
import { cubeText, formatTime, identityLut, imageTensor } from './lut.js';
import { LutRenderer } from './renderer.js';

const $ = id => document.getElementById(id);
const video = $('source-video');
let session, metadata, source, reference, renderer, currentLut;
let sourceUrl, referenceUrl, isVideo = false, busy = false, exportBusy = false;
let revision = 0, sourceRevision = 0, referenceRevision = 0;
let cancelExport;

for (const label of document.querySelectorAll('label[for$="input"]')) {
  label.tabIndex = 0; label.setAttribute('role', 'button');
  label.addEventListener('keydown', event => {
    if (event.key === 'Enter' || event.key === ' ') { event.preventDefault(); $(label.htmlFor).click(); }
  });
}

function status(message, error = false) {
  $('status').textContent = message;
  $('status').classList.toggle('error', error);
}

function updateControls() {
  $('generate').disabled = !session || !source || !reference || busy || exportBusy;
  $('strength').disabled = !currentLut || exportBusy;
  $('download-lut').disabled = !currentLut || busy || exportBusy;
  $('download-media').disabled = !currentLut || busy || exportBusy;
  $('source-input').disabled = $('reference-input').disabled = busy || exportBusy;
  $('demo').disabled = !session || busy || exportBusy;
  $('play').disabled = $('seek').disabled = !isVideo || exportBusy;
  $('cancel-export').hidden = !exportBusy;
}

function invalidateLook() {
  revision++;
  currentLut = undefined;
  if (renderer) renderer.setLut(identityLut());
  for (const element of document.querySelectorAll('.viewer-label, #split-line, #comparison')) element.hidden = true;
  updateControls(); draw();
}

function draw(forceFullGrade = false, maxSize = 1920) {
  if (source && renderer) renderer.draw(source, {
    strength: Number($('strength').value) / 100,
    split: forceFullGrade || exportBusy ? 0 : currentLut ? Number($('comparison').value) / 100 : 1,
    maxSize,
  });
}

function download(blob, filename) {
  const url = URL.createObjectURL(blob), link = document.createElement('a');
  link.href = url; link.download = filename; link.click();
  setTimeout(() => URL.revokeObjectURL(url), 10000);
}

function seekVideo(time) {
  return new Promise((resolve, reject) => {
    const finish = error => {
      clearTimeout(timer); video.removeEventListener('seeked', onSeeked);
      error ? reject(error) : resolve();
    };
    const onSeeked = () => finish();
    const timer = setTimeout(() => finish(new Error('Could not seek this video. Try another format.')), 15000);
    video.addEventListener('seeked', onSeeked);
    try { video.currentTime = time; if (!video.seeking) finish(); }
    catch (error) { finish(error); }
  });
}

async function initialize() {
  try {
    renderer = new LutRenderer($('preview'));
    const response = await fetch('/models/metadata.json');
    if (!response.ok) throw new Error('The trained model is missing. Train and export it using the README commands.');
    metadata = await response.json();
    if (!metadata.trained || metadata.input_size !== 128 || metadata.lut_size !== 16) throw new Error('This model is not compatible with the interface.');
    ort.env.wasm.wasmPaths = '/runtime/';
    ort.env.wasm.numThreads = 1;
    let backend = 'CPU';
    if (navigator.gpu) {
      try {
        session = await ort.InferenceSession.create(`/models/compact-lut.onnx?v=${metadata.sha256}`, { executionProviders: ['webgpu'] });
        // A warm-up confirms the graph can execute, not just load.
        const tensor = new ort.Tensor('float32', new Float32Array(3 * 128 * 128), [1, 3, 128, 128]);
        const output = await session.run({ source: tensor, reference: tensor });
        for (const value of Object.values(output)) value.dispose();
        tensor.dispose(); backend = 'WebGPU';
      } catch (error) {
        console.warn('WebGPU unavailable, using local CPU inference.', error);
        await session?.release(); session = undefined;
      }
    }
    if (!session) session = await ort.InferenceSession.create(`/models/compact-lut.onnx?v=${metadata.sha256}`, { executionProviders: ['wasm'] });
    $('runtime-badge').textContent = `${backend} · model ready`;
    $('runtime-badge').classList.add('ready');
    $('model-note').textContent = `${(metadata.parameters / 1000).toFixed(0)}K parameters · ${(metadata.bytes / 1024).toFixed(0)} KB model`;
    const report = metadata.report;
    if (report) $('metrics').textContent = `Held-out synthetic-grade test: ${report.test.image_psnr_db.toFixed(2)} dB PSNR versus ${report.test.identity_psnr_db.toFixed(2)} dB with no grade. This test uses related crops of the same photograph; it does not measure artistic similarity across unrelated scenes.`;
    status('Choose your footage and a reference to generate a look.');
  } catch (error) {
    status(error.message, true); $('runtime-badge').textContent = 'Model unavailable';
  }
  updateControls();
}

$('source-input').addEventListener('change', async event => {
  const file = event.target.files[0];
  if (!file) return;
  const version = ++sourceRevision;
  const url = URL.createObjectURL(file);
  video.pause();
  source = undefined; isVideo = false; invalidateLook();
  busy = true; updateControls();
  try {
    const nextIsVideo = file.type.startsWith('video/');
    let next;
    if (nextIsVideo) {
      video.src = url;
      await new Promise((resolve, reject) => {
        video.onloadeddata = resolve;
        video.onerror = () => reject(new Error('This browser cannot decode that video. Try an H.264 MP4 or WebM.'));
      });
      // MediaRecorder WebM files often omit duration metadata. Seeking past
      // the end lets the browser discover it without uploading or re-encoding.
      if (video.duration === Infinity) { await seekVideo(1e10); await seekVideo(0); }
      if (!Number.isFinite(video.duration) || !video.duration) throw new Error('The video has no readable duration.');
      next = video;
    } else {
      next = new Image(); next.src = url; await next.decode();
    }
    if (version !== sourceRevision) { URL.revokeObjectURL(url); return; }
    if (sourceUrl) URL.revokeObjectURL(sourceUrl);
    sourceUrl = url; source = next; isVideo = nextIsVideo;
    invalidateLook();
    $('empty-preview').hidden = true;
    $('source-name').textContent = file.name;
    $('viewer-format').textContent = `${next.videoWidth || next.naturalWidth} × ${next.videoHeight || next.naturalHeight}`;
    $('download-media').innerHTML = `${isVideo ? 'Export video' : 'Save image'} <span>↓</span>`;
    $('duration').textContent = isVideo ? formatTime(video.duration) : '—';
    $('time').textContent = '00:00'; $('seek').value = 0; $('play').textContent = '▶';
    status(reference ? 'Ready. Generate a look from this frame and your reference.' : 'Choose a reference image to set the mood.');
    updateControls(); draw();
  } catch (error) { URL.revokeObjectURL(url); $('empty-preview').hidden = false; status(error.message, true); }
  finally { busy = false; updateControls(); }
  event.target.value = '';
});

$('reference-input').addEventListener('change', async event => {
  const file = event.target.files[0]; if (!file) return;
  const version = ++referenceRevision, url = URL.createObjectURL(file);
  busy = true; updateControls();
  try {
    const next = new Image(); next.src = url; await next.decode();
    if (version !== referenceRevision) { URL.revokeObjectURL(url); return; }
    if (referenceUrl) URL.revokeObjectURL(referenceUrl);
    referenceUrl = url; reference = next;
    $('reference-preview').src = url; $('reference-preview').hidden = false;
    $('reference-empty').hidden = true; $('reference-name').textContent = file.name;
    invalidateLook();
    status(source ? 'Ready. Generate your reference-guided look.' : 'Choose a video or image to receive this look.');
  } catch { URL.revokeObjectURL(url); status('That image could not be opened. Try JPG, PNG, or WebP.', true); }
  finally { busy = false; updateControls(); }
  event.target.value = '';
});

$('demo').addEventListener('click', async () => {
  if (!session || busy) return;
  busy = true; updateControls(); video.pause();
  try {
    const images = await Promise.all(['/demo/source.jpg', '/demo/reference.jpg'].map(async path => {
      const image = new Image(); image.src = path; await image.decode(); return image;
    }));
    [source, reference] = images; isVideo = false;
    invalidateLook();
    $('empty-preview').hidden = true;
    $('reference-preview').src = '/demo/reference.jpg'; $('reference-preview').hidden = false;
    $('reference-empty').hidden = true;
    $('reference-name').textContent = 'BSDS300 sample · warm reference grade';
    $('source-name').textContent = 'BSDS300 sample · non-commercial research';
    $('viewer-format').textContent = `${source.naturalWidth} × ${source.naturalHeight}`;
    $('download-media').innerHTML = 'Save image <span>↓</span>';
    $('duration').textContent = '—'; $('time').textContent = '00:00'; $('seek').value = 0;
    status('Sample loaded. Generate a look to run the model on this pair.');
    draw();
  } catch (error) { status(error.message, true); }
  finally { busy = false; updateControls(); }
});

$('generate').addEventListener('click', async () => {
  if (!session || !source || !reference || busy) return;
  busy = true; updateControls();
  const version = revision, started = performance.now();
  let inputs, output;
  try {
    status('Comparing your frame with the reference…');
    await new Promise(resolve => requestAnimationFrame(resolve));
    inputs = {
      source: new ort.Tensor('float32', imageTensor(source), [1, 3, 128, 128]),
      reference: new ort.Tensor('float32', imageTensor(reference), [1, 3, 128, 128]),
    };
    output = await session.run(inputs);
    if (version !== revision) return;
    currentLut = Float32Array.from(output.lut.data);
    renderer.setLut(currentLut);
    for (const element of document.querySelectorAll('.viewer-label, #split-line, #comparison')) element.hidden = false;
    status(`Look generated in ${Math.round(performance.now() - started)} ms. Drag the preview to compare.`);
    draw();
  } catch (error) { status(`Could not generate a look: ${error.message}`, true); }
  finally {
    Object.values(inputs || {}).forEach(value => value.dispose());
    Object.values(output || {}).forEach(value => value.dispose());
    busy = false; updateControls();
  }
});

$('strength').addEventListener('input', () => { $('strength-value').textContent = `${$('strength').value}%`; draw(); });
$('comparison').addEventListener('input', () => { $('split-line').style.left = `${$('comparison').value}%`; draw(); });
$('play').addEventListener('click', async () => {
  if (!isVideo) return;
  try { if (video.paused) await video.play(); else video.pause(); }
  catch (error) { status(error.message, true); }
});
video.addEventListener('play', () => { $('play').textContent = 'Ⅱ'; });
video.addEventListener('pause', () => { $('play').textContent = '▶'; });
video.addEventListener('timeupdate', () => {
  $('time').textContent = formatTime(video.currentTime);
  $('seek').value = video.currentTime / video.duration * 1000 || 0;
});
video.addEventListener('seeked', () => draw());
$('seek').addEventListener('input', () => { if (isVideo && !exportBusy) video.currentTime = Number($('seek').value) / 1000 * video.duration; });
function animate() { if (isVideo && !video.paused && !video.seeking) draw(exportBusy); requestAnimationFrame(animate); }
requestAnimationFrame(animate);

$('download-lut').addEventListener('click', () => {
  if (currentLut) download(new Blob([cubeText(currentLut, Number($('strength').value) / 100)], { type: 'text/plain' }), 'chroma-look.cube');
});

$('download-media').addEventListener('click', async () => {
  if (!currentLut || exportBusy) return;
  if (!isVideo) {
    draw(true, 4096);
    $('preview').toBlob(blob => { if (blob) download(blob, 'chroma-graded.png'); draw(); }, 'image/png');
    return;
  }
  if (!window.MediaRecorder || !$('preview').captureStream || !video.captureStream) {
    status('Video export is not supported in this browser. Export the .cube LUT for your editor.', true); return;
  }
  const type = ['video/webm;codecs=vp9,opus', 'video/webm;codecs=vp8,opus', 'video/mp4'].find(value => MediaRecorder.isTypeSupported(value));
  if (!type) { status('No supported video encoder. Export the .cube LUT instead.', true); return; }
  const previousTime = video.currentTime, wasPaused = video.paused;
  let stream, recorder, originalStream, endedHandler;
  let cancelled = false;
  cancelExport = () => { cancelled = true; video.pause(); endedHandler?.(); };
  exportBusy = true; video.pause(); updateControls();
  try {
    await seekVideo(0);
    if (cancelled) { status('Export cancelled. Your generated look is still available.'); return; }
    draw(true);
    stream = $('preview').captureStream(30);
    originalStream = video.captureStream();
    originalStream.getAudioTracks().forEach(track => stream.addTrack(track));
    const chunks = [];
    recorder = new MediaRecorder(stream, { mimeType: type, videoBitsPerSecond: 10000000 });
    const done = new Promise((resolve, reject) => {
      recorder.ondataavailable = event => { if (event.data.size) chunks.push(event.data); };
      recorder.onstop = resolve; recorder.onerror = event => reject(new Error(event.error?.message || 'Video encoding failed.'));
    });
    const ended = new Promise(resolve => {
      endedHandler = resolve;
      video.addEventListener('ended', endedHandler, { once: true });
      if (cancelled) resolve();
    });
    recorder.start(1000);
    status('Exporting in real time, up to 1080p / 30 fps. Keep this tab visible until playback ends.');
    await video.play(); await ended; recorder.stop(); await done;
    if (!cancelled) {
      download(new Blob(chunks, { type }), type.startsWith('video/mp4') ? 'chroma-graded.mp4' : 'chroma-graded.webm');
      status('Graded video exported. Your look is also available as a .cube LUT.');
    } else status('Export cancelled. Your generated look is still available.');
  } catch (error) { if (recorder?.state === 'recording') recorder.stop(); status(`Export failed: ${error.message}`, true); }
  finally {
    stream?.getTracks().forEach(track => track.stop());
    originalStream?.getTracks().forEach(track => track.stop());
    if (endedHandler) video.removeEventListener('ended', endedHandler);
    cancelExport = undefined;
    video.pause(); video.currentTime = previousTime;
    exportBusy = false; updateControls(); draw();
    if (!wasPaused) video.play().catch(() => {});
  }
});

$('cancel-export').addEventListener('click', () => cancelExport?.());

$('about-toggle').addEventListener('click', event => {
  event.preventDefault(); $('about').hidden = !$('about').hidden;
  $('about-toggle').setAttribute('aria-expanded', String(!$('about').hidden));
});

initialize();
