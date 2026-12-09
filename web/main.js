import * as ort from 'onnxruntime-web/webgpu';
import './style.css';
import { cubeText, formatTime, identityLut, imageTensor, validateLut } from './lut.js';
import { LutRenderer } from './renderer.js';
import { presetNames, readPreset, removePreset, savePreset } from './presets.js';

const $ = id => document.getElementById(id);
const video = $('source-video');
let session, metadata, source, reference, renderer, currentLut;
let sourceUrl, referenceUrl, isVideo = false, busy = false, exportBusy = false;
let imageFiles = [], imageLuts = [];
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
  const locked = busy || exportBusy;
  const needsAnchor = imageFiles.length > 1 && $('shared-lut').checked && !$('lut-source').value;
  $('generate').disabled = !session || !source || !reference || locked || needsAnchor;
  $('preview-image').disabled = $('shared-lut').disabled = $('lut-source').disabled = locked;
  $('strength').disabled = !currentLut || exportBusy;
  $('download-lut').disabled = !currentLut || busy || exportBusy;
  $('download-media').disabled = !currentLut || busy || exportBusy;
  $('source-input').disabled = $('reference-input').disabled = busy || exportBusy;
  $('demo').disabled = !session || busy || exportBusy;
  $('play').disabled = $('seek').disabled = !isVideo || exportBusy;
  $('cancel-export').hidden = !exportBusy || !isVideo;
  const hasPreset = Boolean($('saved-preset').value);
  $('preset-name').disabled = $('save-preset').disabled = !currentLut || locked;
  $('saved-preset').disabled = locked || $('saved-preset').options.length < 2;
  $('apply-preset').disabled = !hasPreset || !source || !renderer || locked;
  $('delete-preset').disabled = !hasPreset || locked;
}

function invalidateLook() {
  imageLuts = [];
  displayLook(undefined);
}

function displayLook(lut) {
  currentLut = lut;
  if (renderer) renderer.setLut(lut || identityLut());
  for (const element of document.querySelectorAll('.viewer-label, #comparison-overlay')) element.hidden = !lut;
  updateControls(); draw();
}

function draw(forceFullGrade = false, maxSize = 1920) {
  if (!source || !renderer) return;
  const canvas = renderer.canvas;
  const { width, height } = canvas;
  renderer.draw(source, {
    strength: Number($('strength').value) / 100,
    split: forceFullGrade || exportBusy ? 0 : currentLut ? Number($('comparison').value) / 100 : 1,
    maxSize,
  });
  if (canvas.width !== width || canvas.height !== height) {
    $('comparison-overlay').style.setProperty('--preview-ratio', canvas.width / canvas.height);
  }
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

function loadVideoFrame(url) {
  return new Promise((resolve, reject) => {
    const readyEvents = ['loadeddata', 'canplay', 'playing'];
    const finish = error => {
      clearTimeout(prime);
      clearTimeout(deadline);
      for (const event of readyEvents) video.removeEventListener(event, checkFrame);
      video.removeEventListener('error', onError);
      video.pause();
      if (error) reject(error);
      else resolve();
    };
    const checkFrame = () => {
      if (video.readyState < video.HAVE_CURRENT_DATA) return;
      if (!video.videoWidth || !video.videoHeight) {
        finish(new Error('This file does not have a readable video track.'));
      } else {
        finish();
      }
    };
    const onError = () => finish(new Error('Could not decode this video. Try an H.264 MP4 or VP9 WebM.'));
    // Some browsers defer decoding a paused video until playback is requested.
    const prime = setTimeout(() => {
      if (video.readyState >= video.HAVE_CURRENT_DATA) checkFrame();
      else video.play().catch(() => {});
    }, 750);
    const deadline = setTimeout(() => {
      if (video.readyState >= video.HAVE_CURRENT_DATA) checkFrame();
      else finish(new Error('Timed out waiting for the first video frame. Try an H.264 MP4 or VP9 WebM.'));
    }, 15000);
    for (const event of readyEvents) video.addEventListener(event, checkFrame);
    video.addEventListener('error', onError);
    video.src = url;
    video.load();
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

function releaseImages(files) {
  for (const { image, url } of files) {
    if (url) URL.revokeObjectURL(url);
    image?.close?.();
  }
}

function releaseSourceFiles() {
  releaseImages(imageFiles);
  if (sourceUrl) {
    URL.revokeObjectURL(sourceUrl);
    sourceUrl = undefined;
    video.removeAttribute('src');
    video.load();
  }
}

function showSource(media, name, nextIsVideo = false) {
  source = media;
  isVideo = nextIsVideo;
  $('source-name').textContent = name;
  const width = media.videoWidth ?? media.naturalWidth ?? media.width;
  const height = media.videoHeight ?? media.naturalHeight ?? media.height;
  $('viewer-format').textContent = `${width} × ${height}`;
  $('empty-preview').hidden = true;
  $('download-media').innerHTML = `${isVideo ? 'Export video' : 'Save image'} <span>↓</span>`;
  $('duration').textContent = isVideo ? formatTime(video.duration) : '—';
  $('time').textContent = '00:00'; $('seek').value = 0; $('play').textContent = '▶';
}

function configureBatch(files) {
  imageFiles = files;
  const multi = files.length > 1;
  $('batch-preview').hidden = $('batch-options').hidden = !multi;
  $('batch-anchor').hidden = true;
  $('shared-lut').checked = false;
  $('preview-image').replaceChildren();
  $('lut-source').replaceChildren(new Option('Choose an image', ''));
  files.forEach((file, index) => {
    const name = `${index + 1}. ${file.name}`;
    $('preview-image').add(new Option(name, String(index)));
    $('lut-source').add(new Option(name, String(index)));
  });
}

$('preview-image').addEventListener('change', () => {
  const index = Number($('preview-image').value);
  const { image, name } = imageFiles[index];
  showSource(image, name);
  displayLook(imageLuts[index]);
});

function updateBatchMode() {
  const shared = $('shared-lut').checked;
  $('batch-anchor').hidden = !shared;
  invalidateLook();
  if (shared && !$('lut-source').value) {
    status('Choose the image that will generate the shared LUT.');
  } else {
    status(reference ? 'Ready to generate looks.' : 'Choose a reference image.');
  }
}

$('shared-lut').addEventListener('change', updateBatchMode);
$('lut-source').addEventListener('change', updateBatchMode);

$('source-input').addEventListener('change', async event => {
  const files = Array.from(event.target.files);
  event.target.value = '';
  if (!files.length || busy || exportBusy) return;
  const nextIsVideo = files.some(file =>
    file.type.startsWith('video/') || /\.(mp4|m4v|mov|webm|ogv|mkv)$/i.test(file.name)
  );
  if (nextIsVideo && files.length > 1) {
    status('Choose one video or a batch of images.', true);
    return;
  }
  busy = true; updateControls();
  const loaded = [];
  try {
    if (nextIsVideo) {
      video.pause();
      releaseSourceFiles();
      configureBatch([]);
      source = undefined; isVideo = false; invalidateLook();
      status(`Opening ${files[0].name}…`);
      sourceUrl = URL.createObjectURL(files[0]);
      await loadVideoFrame(sourceUrl);
      // MediaRecorder WebM files often omit duration metadata.
      if (video.duration === Infinity) { await seekVideo(1e10); await seekVideo(0); }
      if (!Number.isFinite(video.duration) || !video.duration) throw new Error('The video has no readable duration.');
      showSource(video, files[0].name, true);
    } else {
      for (const file of files) {
        if (/\.dng$/i.test(file.name) || file.type === 'image/x-adobe-dng') {
          status(`Developing ${file.name}…`);
          try {
            const { decodeDng } = await import('./raw.js');
            loaded.push({ image: await decodeDng(file), name: file.name });
          } catch (error) {
            throw new Error(`Could not develop ${file.name}. Try exporting it as an sRGB PNG or JPEG.`, { cause: error });
          }
          continue;
        }
        const image = new Image();
        const url = URL.createObjectURL(file);
        loaded.push({ image, url, name: file.name });
        image.src = url;
        try { await image.decode(); }
        catch { throw new Error(`Could not open ${file.name}. Try JPG, PNG, or WebP.`); }
      }
      video.pause();
      releaseSourceFiles();
      configureBatch(loaded);
      showSource(loaded[0].image, loaded[0].name);
    }
    invalidateLook();
    status(reference ? 'Ready to generate looks from your reference.' : 'Choose a reference image.');
  } catch (error) {
    releaseImages(loaded);
    if (!source) {
      releaseSourceFiles();
      $('empty-preview').hidden = false;
      $('source-name').textContent = 'No source selected';
      $('viewer-format').textContent = 'NO MEDIA';
    }
    status(error.message, true);
  } finally {
    busy = false; updateControls();
  }
});

$('reference-input').addEventListener('change', async event => {
  const file = event.target.files[0];
  event.target.value = '';
  if (!file || busy || exportBusy) return;
  const url = URL.createObjectURL(file);
  busy = true; updateControls();
  try {
    const next = new Image(); next.src = url; await next.decode();
    if (referenceUrl) URL.revokeObjectURL(referenceUrl);
    referenceUrl = url; reference = next;
    $('reference-preview').src = url; $('reference-preview').hidden = false;
    $('reference-empty').hidden = true; $('reference-name').textContent = file.name;
    invalidateLook();
    status(source ? 'Ready. Generate your reference-guided look.' : 'Choose a video or image to receive this look.');
  } catch { URL.revokeObjectURL(url); status('That image could not be opened. Try JPG, PNG, or WebP.', true); }
  finally { busy = false; updateControls(); }
});

$('demo').addEventListener('click', async () => {
  if (!session || busy || exportBusy) return;
  busy = true; updateControls(); video.pause();
  try {
    const images = await Promise.all(['/demo/source.jpg', '/demo/reference.jpg'].map(async path => {
      const image = new Image(); image.src = path; await image.decode(); return image;
    }));
    releaseSourceFiles();
    if (referenceUrl) URL.revokeObjectURL(referenceUrl);
    referenceUrl = undefined;
    configureBatch([]);
    showSource(images[0], 'BSDS300 sample · non-commercial research');
    reference = images[1];
    invalidateLook();
    $('reference-preview').src = '/demo/reference.jpg'; $('reference-preview').hidden = false;
    $('reference-empty').hidden = true;
    $('reference-name').textContent = 'BSDS300 sample · warm reference grade';
    status('Sample loaded. Generate a look to run the model on this pair.');
  } catch (error) { status(error.message, true); }
  finally { busy = false; updateControls(); }
});

async function inferLut(media, referenceTensor) {
  const sourceTensor = new ort.Tensor('float32', imageTensor(media), [1, 3, 128, 128]);
  let output;
  try {
    output = await session.run({ source: sourceTensor, reference: referenceTensor });
    const lut = Float32Array.from(output.lut.data);
    validateLut(lut);
    return lut;
  } finally {
    sourceTensor.dispose();
    Object.values(output || {}).forEach(value => value.dispose());
  }
}

$('generate').addEventListener('click', async () => {
  if ($('generate').disabled) return;
  busy = true; updateControls();
  const started = performance.now();
  const shared = imageFiles.length > 1 && $('shared-lut').checked;
  let referenceTensor;
  try {
    status('Comparing your source with the reference…');
    await new Promise(resolve => requestAnimationFrame(resolve));
    referenceTensor = new ort.Tensor('float32', imageTensor(reference), [1, 3, 128, 128]);
    if (shared) {
      const anchor = imageFiles[Number($('lut-source').value)];
      const lut = await inferLut(anchor.image, referenceTensor);
      imageLuts = imageFiles.map(() => lut);
      displayLook(lut);
    } else if (imageFiles.length > 1) {
      const results = [];
      for (const [index, entry] of imageFiles.entries()) {
        status(`Generating look ${index + 1} of ${imageFiles.length}…`);
        results.push(await inferLut(entry.image, referenceTensor));
      }
      imageLuts = results;
      displayLook(results[Number($('preview-image').value)]);
    } else {
      displayLook(await inferLut(source, referenceTensor));
    }
    const elapsed = Math.round(performance.now() - started);
    const result = imageFiles.length > 1
      ? shared ? `One LUT is ready for all ${imageFiles.length} images.` : `Generated ${imageFiles.length} LUTs in ${elapsed} ms.`
      : `Look generated in ${elapsed} ms. Drag the preview to compare.`;
    status(result);
  } catch (error) {
    status(`Could not generate a look: ${error.message}`, true);
  } finally {
    referenceTensor?.dispose();
    busy = false; updateControls();
  }
});

function showStrength() {
  $('strength-value').textContent = `${$('strength').value}%`;
}

function refreshPresets(selection = $('saved-preset').value) {
  const select = $('saved-preset');
  let names;
  try { names = presetNames(); }
  catch { names = []; }
  select.replaceChildren(new Option(names.length ? 'Choose a preset' : 'No saved presets', ''));
  for (const name of names) select.add(new Option(name, name));
  if (names.includes(selection)) select.value = selection;
  updateControls();
}

$('preset-form').addEventListener('submit', event => {
  event.preventDefault();
  if ($('save-preset').disabled) return;
  const name = $('preset-name').value.trim();
  if (!name) {
    status('Enter a preset name.', true);
    return;
  }
  try {
    savePreset(name, currentLut, Number($('strength').value));
    $('preset-name').value = '';
    refreshPresets(name);
    status(`Saved “${name}” in this browser.`);
  } catch (error) {
    status(`Could not save preset. ${error.message}`, true);
  }
});

$('saved-preset').addEventListener('change', updateControls);
$('apply-preset').addEventListener('click', () => {
  if ($('apply-preset').disabled) return;
  const name = $('saved-preset').value;
  try {
    const { lut, strength } = readPreset(name);
    $('strength').value = strength;
    showStrength();
    imageLuts = imageFiles.map(() => lut);
    displayLook(lut);
    status(imageFiles.length > 1 ? `Applied “${name}” to all ${imageFiles.length} images.` : `Applied “${name}”.`);
  } catch (error) {
    status(`Could not apply preset. ${error.message}`, true);
  }
});

$('delete-preset').addEventListener('click', () => {
  if ($('delete-preset').disabled) return;
  const name = $('saved-preset').value;
  try {
    removePreset(name);
    refreshPresets();
    status(`Deleted “${name}”.`);
  } catch (error) {
    status(`Could not delete preset. ${error.message}`, true);
  }
});

window.addEventListener('storage', () => refreshPresets());
$('strength').addEventListener('input', () => { showStrength(); draw(); });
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

function batchExportName() {
  if (imageFiles.length < 2) return '';
  const index = Number($('preview-image').value);
  return `${index + 1}-${imageFiles[index].name.replace(/\.[^.]+$/, '')}`;
}

$('download-lut').addEventListener('click', () => {
  if (!currentLut) return;
  const name = batchExportName();
  const filename = !name ? 'chroma-look.cube' : $('shared-lut').checked ? 'chroma-batch.cube' : `${name}-look.cube`;
  const table = cubeText(currentLut, Number($('strength').value) / 100);
  download(new Blob([table], { type: 'text/plain' }), filename);
});

$('download-media').addEventListener('click', async () => {
  if (!currentLut || exportBusy) return;
  if (!isVideo) {
    exportBusy = true; updateControls();
    try {
      draw(true, 4096);
      const blob = await new Promise(resolve => $('preview').toBlob(resolve, 'image/png'));
      if (!blob) throw new Error('Could not encode the image as PNG.');
      const filename = batchExportName();
      download(blob, filename ? `${filename}-graded.png` : 'chroma-graded.png');
    } catch (error) {
      status(error.message, true);
    } finally {
      exportBusy = false; updateControls(); draw();
    }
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

refreshPresets();
initialize();
