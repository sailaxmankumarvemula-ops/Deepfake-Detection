// Slow, domain-warped colour field behind the hero (raw WebGL, no libraries).
// Renders at half resolution, pauses off-screen and in background tabs, and falls back to the
// static CSS gradient if WebGL isn't available.
import { clamp, reducedMotion, watchVisible } from "../lib/dom.js";

const VERT = "attribute vec2 p; void main(){ gl_Position = vec4(p, 0.0, 1.0); }";
const FRAG = `
precision mediump float;
uniform vec2 u_res; uniform float u_time; uniform vec2 u_mouse;
float hash(vec2 p){ return fract(sin(dot(p, vec2(127.1, 311.7))) * 43758.5453); }
float noise(vec2 p){
  vec2 i = floor(p), f = fract(p); vec2 u = f * f * (3.0 - 2.0 * f);
  return mix(mix(hash(i), hash(i + vec2(1.0, 0.0)), u.x), mix(hash(i + vec2(0.0, 1.0)), hash(i + vec2(1.0, 1.0)), u.x), u.y);
}
float fbm(vec2 p){ float v = 0.0, a = 0.5; for (int i = 0; i < 4; i++){ v += a * noise(p); p *= 2.03; a *= 0.5; } return v; }
void main(){
  vec2 uv = gl_FragCoord.xy / u_res;
  vec2 p = (gl_FragCoord.xy - 0.5 * u_res) / u_res.y;
  float t = u_time * 0.05;
  vec2 q = vec2(fbm(p * 1.5 + t), fbm(p * 1.5 + vec2(5.2, 1.3) - t));
  float f = fbm(p * 1.7 + 2.4 * q + t);
  vec3 base = vec3(0.024, 0.027, 0.047);
  vec3 violet = vec3(0.30, 0.22, 0.92);
  vec3 cyan = vec3(0.10, 0.72, 0.98);
  vec3 col = base;
  col += violet * smoothstep(0.38, 0.95, f) * 0.34;
  col += cyan * smoothstep(0.55, 1.05, q.x * q.y * 2.4 + f * 0.35) * 0.20;
  float d = distance(uv, u_mouse);
  col += cyan * 0.16 * exp(-d * d * 16.0);
  col += (hash(gl_FragCoord.xy + u_time) - 0.5) * 0.012;   // fine grain hides banding
  gl_FragColor = vec4(col, 1.0);
}`;

function compile(gl, type, source) {
  const shader = gl.createShader(type);
  gl.shaderSource(shader, source);
  gl.compileShader(shader);
  if (!gl.getShaderParameter(shader, gl.COMPILE_STATUS)) { gl.deleteShader(shader); return null; }
  return shader;
}

export function initShader(canvas, host) {
  const gl = canvas.getContext("webgl", { antialias: false, alpha: false, powerPreference: "low-power" });
  if (!gl) return null;
  const vs = compile(gl, gl.VERTEX_SHADER, VERT);
  const fs = compile(gl, gl.FRAGMENT_SHADER, FRAG);
  if (!vs || !fs) return null;
  const program = gl.createProgram();
  gl.attachShader(program, vs);
  gl.attachShader(program, fs);
  gl.linkProgram(program);
  if (!gl.getProgramParameter(program, gl.LINK_STATUS)) return null;
  gl.useProgram(program);

  const buffer = gl.createBuffer();
  gl.bindBuffer(gl.ARRAY_BUFFER, buffer);
  gl.bufferData(gl.ARRAY_BUFFER, new Float32Array([-1, -1, 1, -1, -1, 1, 1, 1]), gl.STATIC_DRAW);
  const loc = gl.getAttribLocation(program, "p");
  gl.enableVertexAttribArray(loc);
  gl.vertexAttribPointer(loc, 2, gl.FLOAT, false, 0, 0);
  const uRes = gl.getUniformLocation(program, "u_res");
  const uTime = gl.getUniformLocation(program, "u_time");
  const uMouse = gl.getUniformLocation(program, "u_mouse");

  const mouse = { x: 0.7, y: 0.6, tx: 0.7, ty: 0.6 };
  let visible = true, raf = 0, start = performance.now();

  const resize = () => {
    const scale = 0.5;   // half resolution is plenty for soft gradients
    const w = Math.max(2, Math.round(canvas.clientWidth * scale));
    const h = Math.max(2, Math.round(canvas.clientHeight * scale));
    if (canvas.width !== w || canvas.height !== h) { canvas.width = w; canvas.height = h; }
    gl.viewport(0, 0, w, h);
  };
  const draw = (now) => {
    mouse.x += (mouse.tx - mouse.x) * 0.06;
    mouse.y += (mouse.ty - mouse.y) * 0.06;
    gl.uniform2f(uRes, canvas.width, canvas.height);
    gl.uniform1f(uTime, (now - start) / 1000 + 20);
    gl.uniform2f(uMouse, mouse.x, mouse.y);
    gl.drawArrays(gl.TRIANGLE_STRIP, 0, 4);
  };
  const loop = (now) => { raf = 0; if (visible && !document.hidden) { draw(now); raf = requestAnimationFrame(loop); } };
  const kick = () => { if (!raf && !reducedMotion()) raf = requestAnimationFrame(loop); };

  host.addEventListener("pointermove", (event) => {
    const r = host.getBoundingClientRect();
    mouse.tx = clamp((event.clientX - r.left) / r.width, 0, 1);
    mouse.ty = 1 - clamp((event.clientY - r.top) / r.height, 0, 1);
  }, { passive: true });
  window.addEventListener("resize", () => { resize(); if (reducedMotion()) draw(performance.now()); });
  document.addEventListener("visibilitychange", kick);
  watchVisible(host, (v) => { visible = v; if (v) kick(); });

  resize();
  draw(performance.now());
  canvas.classList.add("is-ready");
  kick();
  return { destroy() { cancelAnimationFrame(raf); visible = false; } };
}
