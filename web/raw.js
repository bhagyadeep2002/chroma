import LibRaw from 'libraw-wasm';

export async function decodeDng(file) {
  const raw = new LibRaw();
  let timeout;
  let decoded;
  try {
    const develop = async () => {
      await raw.open(new Uint8Array(await file.arrayBuffer()), {
        halfSize: false,
        useCameraWb: true,
        outputColor: 1,
        outputBps: 8,
        gamm: [1 / 2.4, 12.92],
      });
      return raw.imageData();
    };
    const deadline = new Promise((_, reject) => {
      timeout = setTimeout(() => reject(new Error('RAW decoding timed out.')), 45000);
    });
    decoded = await Promise.race([develop(), deadline]);
  } finally {
    clearTimeout(timeout);
    raw.dispose();
  }

  const pixelCount = decoded?.width * decoded?.height;
  if (!Number.isSafeInteger(pixelCount) || pixelCount < 1 ||
      decoded.bits !== 8 || decoded.colors !== 3 || decoded.data?.length !== pixelCount * 3) {
    throw new Error('The RAW decoder did not return an RGB image.');
  }

  const rgba = new Uint8ClampedArray(pixelCount * 4);
  const rgb = decoded.data;
  for (let i = 0, j = 0; i < rgb.length; i += 3, j += 4) {
    rgba[j] = rgb[i];
    rgba[j + 1] = rgb[i + 1];
    rgba[j + 2] = rgb[i + 2];
    rgba[j + 3] = 255;
  }
  return createImageBitmap(new ImageData(rgba, decoded.width, decoded.height));
}
