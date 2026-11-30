const TAU = Math.PI * 2;

function surface(width, height) {
  const canvas = document.createElement("canvas");
  canvas.width = width;
  canvas.height = height;
  return canvas.getContext("2d");
}
function mix(a, b, t) { return a + t * (b - a); }
function noise(x, y) {
  function hash(a, b) {
    let h = Math.imul(a | 0, 374761393) + Math.imul(b | 0, 668265263);
    h = Math.imul(h ^ (h >>> 13), 1274126177);
    return ((h ^ (h >>> 16)) >>> 0) / 4294967296;
  }
  const i = Math.floor(x), j = Math.floor(y);
  let fx = x - i, fy = y - j;
  fx = fx * fx * (3 - 2 * fx);
  fy = fy * fy * (3 - 2 * fy);
  return mix(mix(hash(i, j), hash(i + 1, j), fx), mix(hash(i, j + 1), hash(i + 1, j + 1), fx), fy);
}
function cloud(x, y) {
  return noise(x, y) * .53 + noise(x * 2.09 + 12, y * 2.09) * .25 + noise(x * 4.1, y * 4.1 + 3) * .13 + noise(x * 8.27, y * 8.27) * .065 + noise(x * 16.5 + 1, y * 16.5) * .025;
}

export function cloudBackdrop() {
  const c = surface(512, 256), pic = c.createImageData(512, 256), d = pic.data;
  for (let y = 0; y < 256; y++) for (let x = 0; x < 512; x++) {
    const u = x / 511, v = y / 255, p = (y * 512 + x) * 4;
    const a = cloud(u * 5.8, .4 + v * 3.8), b = cloud(u * 9.1 + a * 3.4, v * 5.2 - a * 2.6);
    const dist = Math.hypot((u - .5) * 1.45, (v - .5) * 1.15);
    const aura = Math.max(0, 1 - dist * 1.15);
    const nebula = Math.min(1, Math.max(0, (b * .82 + a * .45 - .38) * 1.8));
    d[p] = Math.min(255, mix(7, 46 + 44 * b, nebula * .62) + aura * 22);
    d[p + 1] = Math.min(255, mix(15, 58 + 38 * a, nebula * .72) + aura * 38);
    d[p + 2] = Math.min(255, mix(24, 74 + 42 * b, nebula * .76) + aura * 44);
    d[p + 3] = 255;
  }
  c.putImageData(pic, 0, 0);
  // Subtle starfield glints inspired by the celestial armillary aesthetic
  c.fillStyle = "rgba(231,191,124,0.55)";
  for (let i = 0; i < 42; i++) {
    const sx = ((i * 97 + 31) % 500) + 6;
    const sy = ((i * 53 + 19) % 244) + 6;
    const sr = i % 5 === 0 ? 1.4 : 0.8;
    c.beginPath(); c.arc(sx, sy, sr, 0, TAU); c.fill();
  }
  return c.canvas.toDataURL();
}

// Filigree metallic band with cybernetic micro-traces and angelic oculi along each ring.
export function bandTile() {
  const c = surface(256, 128);
  const metal = c.createLinearGradient(0, 0, 0, 128);
  for (const [stop, color] of [
    [0, "#4e3026"], [.04, "#f0c89f"], [.09, "#653e32"], [.18, "#be8368"],
    [.40, "#f5cb9e"], [.58, "#c99676"], [.80, "#9e6650"], [.91, "#603d31"],
    [.96, "#f7d4aa"], [1, "#4b2e25"]
  ]) metal.addColorStop(stop, color);
  c.fillStyle = metal; c.fillRect(0, 0, 256, 128);

  // Cybernetic circuit grooves & tick graduations (armillary / precision instrument feel)
  c.strokeStyle = "rgba(25, 42, 48, 0.55)";
  c.lineWidth = 1.5;
  for (const y of [16, 112]) {
    c.beginPath(); c.moveTo(0, y); c.lineTo(256, y); c.stroke();
  }
  for (let x = 8; x < 256; x += 16) {
    c.beginPath(); c.moveTo(x, 12); c.lineTo(x, 22); c.moveTo(x, 106); c.lineTo(x, 116); c.stroke();
  }

  // Filigree waves
  c.strokeStyle = "#6c4539"; c.lineWidth = 2;
  for (const s of [-1, 1]) {
    for (const start of [-128, 0, 128, 256]) {
      c.beginPath(); c.moveTo(start - 64, 64); c.bezierCurveTo(start - 4, 64 + s * 54, start + 4, 64 + s * 54, start + 64, 64);
      c.stroke();
      c.translate(0, -s * 2); c.strokeStyle = "#fadca8"; c.lineWidth = 1.2; c.stroke(); c.translate(0, s * 2);
      c.strokeStyle = "#6c4539"; c.lineWidth = 2;
    }
  }

  // Embedded Ophanim mechanical oculus
  c.save(); c.translate(128, 64);
  const eye = new Path2D();
  eye.moveTo(-60, 0); eye.bezierCurveTo(-18, -38, 22, -38, 60, 0); eye.bezierCurveTo(22, 38, -18, 38, -60, 0);
  c.lineWidth = 5.5; c.strokeStyle = "#5f3a2e"; c.stroke(eye);
  c.fillStyle = "#e8dac2"; c.fill(eye);
  const iris = c.createRadialGradient(0, 0, 0, 0, 0, 24);
  iris.addColorStop(0, "#0b1a22"); iris.addColorStop(.36, "#103244");
  iris.addColorStop(.44, "#4b95a6"); iris.addColorStop(.72, "#79c2c0");
  iris.addColorStop(.90, "#386875"); iris.addColorStop(1, "#1c2f36");
  c.fillStyle = iris; c.beginPath(); c.arc(0, 0, 24, 0, TAU); c.fill();
  for (let i = 0; i < 64; i++) {
    const a = TAU * i / 64;
    c.strokeStyle = i % 2 ? "rgba(210,240,234,0.52)" : "rgba(24,70,84,0.6)";
    c.lineWidth = .7;
    c.beginPath(); c.moveTo(10 * Math.cos(a), 10 * Math.sin(a)); c.lineTo(22 * Math.cos(a + .04), 22 * Math.sin(a + .04)); c.stroke();
  }
  c.fillStyle = "#f4f2da"; c.beginPath(); c.arc(-5, -7, 3.2, 0, TAU); c.fill();
  c.restore();

  // Golden sensor rivets at tile seams
  for (const x of [0, 22, 234, 256]) {
    c.fillStyle = "#f9d9ad"; c.beginPath(); c.arc(x, 64, 3.4, 0, TAU); c.fill();
    c.strokeStyle = "#5f3b2f"; c.lineWidth = 1; c.stroke();
  }
  return c.canvas;
}

// High-detail cybernetic-organic central eye texture (deep cyan/blue mechanical iris)
export function globeTile() {
  const w = 512, h = 256, c = surface(w, h), pic = c.createImageData(w, h), d = pic.data;
  for (let y = 0; y < h; y++) for (let x = 0; x < w; x++) {
    const a = TAU * x / (w - 1), t = Math.PI * y / (h - 1);
    const nx = Math.sin(t) * Math.cos(a), ny = Math.cos(t), nz = Math.sin(t) * Math.sin(a);
    const radius = Math.acos(Math.max(-1, Math.min(1, nz))), angle = Math.atan2(ny, nx);
    const turbulence = cloud(nx * 7 + 8, ny * 7 - 3);
    // Porcelain-ivory sclera with subtle metallic rim around the iris
    let r = 186 + turbulence * 54, g = 172 + turbulence * 54, b = 166 + turbulence * 54;
    const vein = Math.max(0, 1 - Math.abs(Math.sin(nx * 20 + ny * 7 + turbulence * 16)) * 22) * .22;
    r += vein * 22; g -= vein * 42; b -= vein * 34;

    if (radius < 1.04 && radius >= .94) {
      // Gold-bronze cybernetic bezel ring around the iris
      const ringT = (radius - .94) / .10;
      const groove = .75 + .25 * Math.sin(angle * 48);
      r = mix(198, 128, Math.abs(ringT - .5) * 2) * groove;
      g = mix(156, 94, Math.abs(ringT - .5) * 2) * groove;
      b = mix(98, 56, Math.abs(ringT - .5) * 2) * groove;
    } else if (radius < .94) {
      const q = radius / .94;
      const radialFibers = (Math.sin(angle * 150 + 6 * turbulence + q * 9) + Math.sin(angle * 74 - q * 5 + turbulence * 7) + 2) / 4;
      const techRing = Math.abs(q - .64) < .024 ? .42 : 0;
      const fog = (.32 + radialFibers * .68) * Math.max(.18, Math.sin(Math.PI * q));
      r = 8 + fog * 52 + techRing * 170;
      g = 56 + fog * 145 + techRing * 160;
      b = 108 + fog * 142 + techRing * 120;
      if (q < .35) {
        const v = Math.pow(q / .35, 7);
        r = 4 + v * 6; g = 12 + v * 16; b = 22 + v * 28;
      } else if (q > .88) {
        const v = (q - .88) / .12;
        r = mix(r, 15, v); g = mix(g, 38, v); b = mix(b, 58, v);
      }
    }
    const k = 4 * (y * w + x);
    d[k] = r; d[k + 1] = g; d[k + 2] = b; d[k + 3] = 255;
  }
  c.putImageData(pic, 0, 0);
  return c.canvas;
}
