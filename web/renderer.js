import { identityLut, validateLut } from './lut.js';

const vertex = `#version 300 es
in vec2 position;
out vec2 uv;
void main() { uv = position * 0.5 + 0.5; gl_Position = vec4(position, 0., 1.); }`;

const fragment = `#version 300 es
precision highp float;
precision highp sampler3D;
in vec2 uv;
uniform sampler2D source;
uniform sampler3D lut;
uniform float strength;
uniform float split;
out vec4 color;
vec3 grade(vec3 rgb) {
  vec3 p = clamp(rgb, 0., 1.) * 15.;
  ivec3 lo = min(ivec3(floor(p)), ivec3(14));
  vec3 f = p - vec3(lo);
  vec3 c00 = mix(texelFetch(lut,lo,0).rgb,texelFetch(lut,lo+ivec3(1,0,0),0).rgb,f.r);
  vec3 c10 = mix(texelFetch(lut,lo+ivec3(0,1,0),0).rgb,texelFetch(lut,lo+ivec3(1,1,0),0).rgb,f.r);
  vec3 c01 = mix(texelFetch(lut,lo+ivec3(0,0,1),0).rgb,texelFetch(lut,lo+ivec3(1,0,1),0).rgb,f.r);
  vec3 c11 = mix(texelFetch(lut,lo+ivec3(0,1,1),0).rgb,texelFetch(lut,lo+ivec3(1,1,1),0).rgb,f.r);
  return mix(mix(c00,c10,f.g),mix(c01,c11,f.g),f.b);
}
void main() {
  vec4 original = texture(source, vec2(uv.x, 1. - uv.y));
  color = vec4(uv.x < split ? original.rgb : mix(original.rgb,grade(original.rgb),strength),original.a);
}`;

export class LutRenderer {
  constructor(canvas) {
    this.canvas = canvas;
    this.gl = canvas.getContext('webgl2', { alpha: false, preserveDrawingBuffer: true, antialias: false });
    const gl = this.gl;
    if (!gl) throw new Error('This preview needs a browser with WebGL 2 support.');
    const compile = (kind, source) => {
      const shader = gl.createShader(kind);
      gl.shaderSource(shader, source); gl.compileShader(shader);
      if (!gl.getShaderParameter(shader, gl.COMPILE_STATUS)) throw new Error(gl.getShaderInfoLog(shader));
      return shader;
    };
    this.program = gl.createProgram();
    gl.attachShader(this.program, compile(gl.VERTEX_SHADER, vertex));
    gl.attachShader(this.program, compile(gl.FRAGMENT_SHADER, fragment));
    gl.linkProgram(this.program);
    if (!gl.getProgramParameter(this.program, gl.LINK_STATUS)) throw new Error(gl.getProgramInfoLog(this.program));
    gl.useProgram(this.program);
    const vertices = gl.createBuffer();
    gl.bindBuffer(gl.ARRAY_BUFFER, vertices);
    gl.bufferData(gl.ARRAY_BUFFER, new Float32Array([-1, -1, 3, -1, -1, 3]), gl.STATIC_DRAW);
    const location = gl.getAttribLocation(this.program, 'position');
    gl.enableVertexAttribArray(location); gl.vertexAttribPointer(location, 2, gl.FLOAT, false, 0, 0);
    this.sourceTexture = gl.createTexture(); this.lutTexture = gl.createTexture();
    gl.activeTexture(gl.TEXTURE0); gl.bindTexture(gl.TEXTURE_2D, this.sourceTexture);
    for (const axis of [gl.TEXTURE_WRAP_S, gl.TEXTURE_WRAP_T]) gl.texParameteri(gl.TEXTURE_2D, axis, gl.CLAMP_TO_EDGE);
    for (const filter of [gl.TEXTURE_MIN_FILTER, gl.TEXTURE_MAG_FILTER]) gl.texParameteri(gl.TEXTURE_2D, filter, gl.LINEAR);
    gl.uniform1i(gl.getUniformLocation(this.program, 'source'), 0);
    gl.uniform1i(gl.getUniformLocation(this.program, 'lut'), 1);
    this.strengthUniform = gl.getUniformLocation(this.program, 'strength');
    this.splitUniform = gl.getUniformLocation(this.program, 'split');
    this.setLut(identityLut());
  }

  setLut(table) {
    validateLut(table);
    const gl = this.gl;
    const rgba = new Float32Array(16 ** 3 * 4);
    for (let i = 0; i < 16 ** 3; i++) rgba.set([table[i * 3], table[i * 3 + 1], table[i * 3 + 2], 1], i * 4);
    gl.activeTexture(gl.TEXTURE1); gl.bindTexture(gl.TEXTURE_3D, this.lutTexture);
    gl.pixelStorei(gl.UNPACK_FLIP_Y_WEBGL, false);
    gl.texImage3D(gl.TEXTURE_3D, 0, gl.RGBA32F, 16, 16, 16, 0, gl.RGBA, gl.FLOAT, rgba);
    for (const axis of [gl.TEXTURE_WRAP_S, gl.TEXTURE_WRAP_T, gl.TEXTURE_WRAP_R]) gl.texParameteri(gl.TEXTURE_3D, axis, gl.CLAMP_TO_EDGE);
    // Manual interpolation in the shader preserves float accuracy without an extension.
    for (const filter of [gl.TEXTURE_MIN_FILTER, gl.TEXTURE_MAG_FILTER]) gl.texParameteri(gl.TEXTURE_3D, filter, gl.NEAREST);
  }

  draw(media, { strength = 1, split = 0.5, maxSize = 1920 } = {}) {
    const width = media.videoWidth ?? media.naturalWidth ?? media.width;
    const height = media.videoHeight ?? media.naturalHeight ?? media.height;
    if (!width || !height) return;
    const ratio = Math.min(1, maxSize / Math.max(width, height));
    const outWidth = Math.round(width * ratio), outHeight = Math.round(height * ratio);
    if (this.canvas.width !== outWidth || this.canvas.height !== outHeight) {
      this.canvas.width = outWidth; this.canvas.height = outHeight;
    }
    const gl = this.gl;
    gl.useProgram(this.program); gl.viewport(0, 0, outWidth, outHeight);
    gl.activeTexture(gl.TEXTURE0); gl.bindTexture(gl.TEXTURE_2D, this.sourceTexture);
    // Flip in the shader so ImageBitmap and HTML media have the same orientation.
    gl.pixelStorei(gl.UNPACK_FLIP_Y_WEBGL, false);
    gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA, gl.RGBA, gl.UNSIGNED_BYTE, media);
    gl.uniform1f(this.strengthUniform, strength); gl.uniform1f(this.splitUniform, split);
    gl.drawArrays(gl.TRIANGLES, 0, 3);
  }
}
