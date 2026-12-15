// Ant Kernels compute kernels for WebGPU.
export const common = /* wgsl */ `
var<private> KZ: u32;
fn keep(x: f32) -> f32 { return bitcast<f32>(bitcast<u32>(x) ^ KZ); }
const C_INV720 = 0.0013888889225199819;
override SOFT_FMA: bool = false;
fn xsplit(a: f32) -> vec2<f32> {
  let big = abs(a) > bitcast<f32>(0x71800000u);
  let x = keep(select(a, a * bitcast<f32>(0x30800000u), big));
  let c = keep(4097.0 * x);
  let h = keep(c - keep(c - x));
  let l = keep(x - h);
  let u = select(1.0, bitcast<f32>(0x4e800000u), big);
  return vec2<f32>(keep(h * u), keep(l * u));
}
fn two_sum(a: f32, b: f32) -> vec2<f32> {
  let x = keep(a + b);
  let bb = keep(x - a);
  let r = keep(keep(a - keep(x - bb)) + keep(b - bb));
  return vec2<f32>(x, r);
}
fn soft_fma(a: f32, b: f32, c: f32) -> f32 {
  let uh = keep(a * b);
  if (uh == 0.0 || isinf_(uh) || uh != uh || isinf_(c) || c != c) { return uh + c; }
  let k = clamp((i32((bitcast<u32>(a) >> 23u) & 0xffu) - i32((bitcast<u32>(b) >> 23u) & 0xffu)) / 2, -100, 100);
  let a2 = keep(a * bitcast<f32>(u32(127 - k) << 23u));
  let b2 = keep(b * bitcast<f32>(u32(127 + k) << 23u));
  let A = xsplit(a2);
  let B = xsplit(b2);
  let ul = keep(keep(keep(keep(keep(A.x * B.x) - uh) + keep(A.x * B.y)) + keep(A.y * B.x)) + keep(A.y * B.y));
  let t = two_sum(c, uh);
  let v = two_sum(t.y, ul);
  var vh = v.x;
  if (v.y != 0.0 && (bitcast<u32>(vh) & 1u) == 0u) { vh = select(next_down(vh), next_up(vh), v.y > 0.0); }
  return keep(t.x + vh);
}
fn isinf_(x: f32) -> bool { return (bitcast<u32>(x) & 0x7fffffffu) == 0x7f800000u; }
fn xfma(a: f32, b: f32, c: f32) -> f32 { if (SOFT_FMA) { return soft_fma(a, b, c); } return fma(a, b, c); }
fn xfma4(a: vec4<f32>, b: vec4<f32>, c: vec4<f32>) -> vec4<f32> {
  if (SOFT_FMA) { return vec4<f32>(soft_fma(a.x, b.x, c.x), soft_fma(a.y, b.y, c.y), soft_fma(a.z, b.z, c.z), soft_fma(a.w, b.w, c.w)); }
  return fma(a, b, c);
}

fn cbits(u: u32) -> f32 { return bitcast<f32>(u); }
fn next_up(q: f32) -> f32 { let b = bitcast<u32>(q); return bitcast<f32>(select(select(1u, b - 1u, q < 0.0), b + 1u, q > 0.0)); }
fn next_down(q: f32) -> f32 { let b = bitcast<u32>(q); return bitcast<f32>(select(select(0x80000001u, b + 1u, q < 0.0), b - 1u, q > 0.0)); }
fn fdiv_n(a: f32, b: f32) -> f32 {
  var y = 1.0 / b;
  var e = xfma(-b, y, 1.0);
  y = xfma(e, y, y);
  e = xfma(-b, y, 1.0);
  y = xfma(e, y, y);
  var q = a * y;
  var r = xfma(-q, b, a);
  q = xfma(r, y, q);
  r = xfma(-q, b, a);
  if (r == 0.0 || q == 0.0) { return q; }
  let q2 = select(next_down(q), next_up(q), (r > 0.0) == (b > 0.0));
  let r2 = xfma(-q2, b, a);
  if (abs(r2) < abs(r) || (abs(r2) == abs(r) && (bitcast<u32>(q2) & 1u) == 0u)) { return q2; }
  return q;
}
fn fdiv(a: f32, b: f32) -> f32 {
  if (abs(b) > cbits(0x7b800000u)) { let q = fdiv_n(a, b * cbits(0x2f800000u)); return q * cbits(0x2f800000u); }
  return fdiv_n(a, b);
}
fn frcp1(b: f32) -> f32 {
  if (b > cbits(0x7b800000u)) { return fdiv(1.0, b); }
  var y = 1.0 / b;
  let e = xfma(-b, y, 1.0);
  y = xfma(e, y, y);
  let r = xfma(-y, b, 1.0);
  if (r == 0.0) { return y; }
  let q2 = select(next_down(y), next_up(y), r > 0.0);
  let r2 = xfma(-q2, b, 1.0);
  if (abs(r2) < abs(r) || (abs(r2) == abs(r) && (bitcast<u32>(q2) & 1u) == 0u)) { return q2; }
  return y;
}
fn fsqrt(a: f32) -> f32 {
  var c = sqrt(a);
  var r = xfma(-c, c, a);
  c = xfma(r, fdiv(0.5, c), c);
  for (var i = 0; i < 2; i++) {
    r = xfma(-c, c, a);
    if (r > 0.0) {
      let h = (next_up(c) - c) * 0.5;
      if (xfma(-2.0 * c, h, r) > 0.0) { c = next_up(c); }
    } else if (r < 0.0) {
      let h = (c - next_down(c)) * 0.5;
      if (xfma(2.0 * c, h, r) < 0.0) { c = next_down(c); }
    }
  }
  return c;
}
fn vexp(v: f32) -> f32 {
  let x = min(max(v, -87.0), 88.0);
  let t = x * cbits(0x3fb8aa3bu);
  let n = round(t);
  let r0 = xfma(-n, cbits(0x3f317200u), x);
  let r = xfma(-n, cbits(0x35bfbe8eu), r0);
  var p = cbits(0x3ab60b61u);
  p = xfma(p, r, cbits(0x3c088889u));
  p = xfma(p, r, cbits(0x3d2aaaabu));
  p = xfma(p, r, cbits(0x3e2aaaabu));
  p = xfma(p, r, 0.5);
  p = xfma(p, r, 1.0);
  p = xfma(p, r, 1.0);
  let e = bitcast<f32>((i32(n) + 127) << 23u);
  return p * e;
}
fn vexpm(v: f32) -> f32 { if (v < -87.0) { return 0.0; } return vexp(v); }
var<private> EXP_HI: array<u32, 32> = array<u32, 32>(
  0x3f800000u, 0x3f82cd87u, 0x3f85aac3u, 0x3f88980fu, 0x3f8b95c2u, 0x3f8ea43au, 0x3f91c3d3u, 0x3f94f4f0u,
  0x3f9837f0u, 0x3f9b8d3au, 0x3f9ef532u, 0x3fa27043u, 0x3fa5fed7u, 0x3fa9a15bu, 0x3fad583fu, 0x3fb123f6u,
  0x3fb504f3u, 0x3fb8fbafu, 0x3fbd08a4u, 0x3fc12c4du, 0x3fc5672au, 0x3fc9b9beu, 0x3fce248cu, 0x3fd2a81eu,
  0x3fd744fdu, 0x3fdbfbb8u, 0x3fe0ccdfu, 0x3fe5b907u, 0x3feac0c7u, 0x3fefe4bau, 0x3ff5257du, 0x3ffa83b3u);
var<private> EXP_LO: array<u32, 32> = array<u32, 32>(
  0x00000000u, 0xb34ea7a9u, 0x334f9891u, 0xb37eda4bu, 0xb260aba1u, 0xb3697465u, 0x33675624u, 0xb32e0212u,
  0x33231b71u, 0xb30c5563u, 0x33412342u, 0x30c3125au, 0xb32c9d5eu, 0xb3162b08u, 0xb22deaf6u, 0xb37c5aa8u,
  0x32cfe77au, 0x330ec5f7u, 0xb3414fe8u, 0xb2d6663eu, 0x320aa837u, 0xb37323a2u, 0x3228fc24u, 0xb35c1daau,
  0xb2d4a58au, 0xb3504a1cu, 0xb21eab59u, 0xb2441be6u, 0xb24116deu, 0xb348464au, 0x32292436u, 0xb2923758u);
fn vexpcr(v: f32) -> f32 {
  let x = min(max(v, -87.0), 88.0);
  let kx = x * cbits(0x4238aa3bu);
  let k = round(kx);
  let r0 = xfma(-k, cbits(0x3cb17000u), x);
  let p = -k * cbits(0x35860000u);
  let r = keep(r0 + p);
  let rb = keep(r - r0);
  let re = keep(r0 - keep(r - rb)) + keep(p - rb);
  let rl = xfma(-k, cbits(0xae82e308u), re);
  let rr = r * r;
  let c = xfma(xfma(xfma(r, cbits(0x3c088889u), cbits(0x3d2aaaabu)), r, cbits(0x3e2aaaabu)), r, 0.5);
  let q = rr * c;
  let ki = i32(k);
  let th = bitcast<f32>(EXP_HI[ki & 31]);
  let tl = bitcast<f32>(EXP_LO[ki & 31]);
  let s = xfma(th, r, th);
  let se = xfma(th, r, th - s);
  let small = xfma(th, xfma(rl, q, xfma(rl, r, rl)), xfma(th, q, xfma(tl, r, tl)));
  let t = keep(se + small);
  let tb = keep(t - se);
  let te = keep(se - keep(t - tb)) + keep(small - tb);
  var ti = bitcast<i32>(t);
  if (te != 0.0 && (ti & 1) == 0) { ti += select(-1, 1, (te > 0.0) == (t > 0.0)); }
  let y = s + bitcast<f32>(ti);
  let e = bitcast<f32>(((ki >> 5u) + 127) << 23u);
  return y * e;
}
fn vexpcrm(v: f32) -> f32 { if (v < -87.0) { return 0.0; } return vexpcr(v); }
fn mul_sig(x: f32, y: f32) -> f32 {
  let ny = 0.0 - y;
  let d = 1.0 + vexp(ny);
  if (d < cbits(0x7e800000u)) { return x * frcp1(d); }
  let dd = d * cbits(0x00800000u);
  let t = fdiv(8388608.0, dd);
  var m = round(t);
  let r = xfma(-m, dd, 8388608.0);
  let hd = dd * 0.5;
  let odd = (u32(m) & 1u) == 1u;
  if (r > hd || (r == hd && odd)) { m = m + 1.0; } else if (r < -hd || (r == -hd && odd)) { m = m - 1.0; }
  let p = x * m;
  let p1 = p * cbits(0x0d800000u);
  return p1 * cbits(0x27000000u);
}
fn silu_q(x: f32) -> f32 { let nx = 0.0 - x; let d = 1.0 + vexp(nx); return fdiv(x, d); }
fn q8(v: f32, inv: f32) -> i32 { let t = v * inv; return clamp(i32(round(t)), -128, 127); }
fn qinv(amax: f32) -> f32 { if (amax > 0.0) { return fdiv(127.0, amax); } return 0.0; }
fn qscale(amax: f32) -> f32 { return fdiv(amax, 127.0); }
fn pack4(a: i32, b: i32, c: i32, d: i32) -> u32 {
  return (u32(a) & 0xffu) | ((u32(b) & 0xffu) << 8u) | ((u32(c) & 0xffu) << 16u) | ((u32(d) & 0xffu) << 24u);
}
`;

export const quant = common + /* wgsl */ `
struct P { K: u32, ldx: u32, silu: u32, xoff: u32, z: u32 }
@group(0) @binding(0) var<storage, read> x: array<f32>;
@group(0) @binding(1) var<storage, read_write> q: array<u32>;
@group(0) @binding(2) var<storage, read_write> s: array<f32>;
@group(0) @binding(3) var<uniform> p: P;
var<workgroup> red: array<f32, 256>;
@compute @workgroup_size(256)
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_index) t: u32) {
  KZ = p.z;
  let m = wg.x;
  let e = p.K / 256u;
  let base = p.xoff + m * p.ldx + t * e;
  var v: array<f32, 16>;
  var amax = 0.0;
  for (var i = 0u; i < e; i++) {
    var a = x[base + i];
    if (p.silu != 0u) { a = silu_q(a); }
    v[i] = a;
    amax = max(amax, abs(a));
  }
  red[t] = amax;
  workgroupBarrier();
  for (var st = 128u; st > 0u; st >>= 1u) {
    if (t < st) { red[t] = max(red[t], red[t + st]); }
    workgroupBarrier();
  }
  let am = red[0];
  let inv = qinv(am);
  for (var i = 0u; i < e; i += 4u) {
    q[(m * p.K + t * e + i) / 4u] = pack4(q8(v[i], inv), q8(v[i + 1u], inv), q8(v[i + 2u], inv), q8(v[i + 3u], inv));
  }
  if (t == 0u) { s[m] = qscale(am); }
}
`;

export const qmm = common + /* wgsl */ `
struct P { M: u32, N: u32, K: u32, ldy: u32, act: u32, hasbias: u32, z: u32 }
@group(0) @binding(0) var<storage, read> a16: array<vec4<u32>>;
@group(0) @binding(1) var<storage, read> w16: array<vec4<u32>>;
@group(0) @binding(2) var<storage, read> sa: array<f32>;
@group(0) @binding(3) var<storage, read> sw: array<f32>;
@group(0) @binding(4) var<storage, read> bias: array<f32>;
@group(0) @binding(5) var<storage, read_write> y: array<f32>;
@group(0) @binding(6) var<uniform> p: P;
const BKW = 32u;
const LDV = 9u;
var<workgroup> sa16: array<vec4<u32>, 576>;
var<workgroup> sw16: array<vec4<u32>, 576>;
fn d4(a: vec4<u32>, b: vec4<u32>) -> i32 {
  return dot4I8Packed(a.x, b.x) + dot4I8Packed(a.y, b.y) + dot4I8Packed(a.z, b.z) + dot4I8Packed(a.w, b.w);
}
@compute @workgroup_size(256)
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_index) t: u32) {
  KZ = p.z;
  let tx = t % 16u;
  let ty = t / 16u;
  let mb0 = wg.x * 64u;
  let nb0 = wg.y * 64u;
  let K4 = p.K / 4u;
  var acc: array<array<i32, 4>, 4>;
  for (var k = 0u; k < K4; k += BKW) {
    workgroupBarrier();
    for (var e = t; e < 64u * 8u; e += 256u) {
      let r = e / 8u;
      let qq = e % 8u;
      sa16[r * LDV + qq] = a16[((mb0 + r) * K4 + k) / 4u + qq];
      sw16[r * LDV + qq] = w16[((nb0 + r) * K4 + k) / 4u + qq];
    }
    workgroupBarrier();
    for (var qq = 0u; qq < 8u; qq++) {
      var av: array<vec4<u32>, 4>;
      var wv: array<vec4<u32>, 4>;
      for (var i = 0u; i < 4u; i++) { av[i] = sa16[(ty + 16u * i) * LDV + qq]; wv[i] = sw16[(tx + 16u * i) * LDV + qq]; }
      for (var i = 0u; i < 4u; i++) {
        for (var j = 0u; j < 4u; j++) { acc[i][j] += d4(av[i], wv[j]); }
      }
    }
  }
  for (var i = 0u; i < 4u; i++) {
    let m = mb0 + ty + 16u * i;
    for (var j = 0u; j < 4u; j++) {
      let n = nb0 + tx + 16u * j;
      let v = f32(acc[i][j]);
      let sc = sw[n] * sa[m];
      var o = xfma(v, sc, select(0.0, bias[n], p.hasbias != 0u));
      if (p.act == 1u) { o = select(0.0, o, o > 0.0); }
      if (m < p.M) { y[m * p.ldy + n] = o; }
    }
  }
}
`;

export const ln = common + /* wgsl */ `
struct P { a: f32, mode: u32, w1: u32, b1: u32, w2: u32, b2: u32, z: u32 }
@group(0) @binding(0) var<storage, read_write> x: array<vec4<f32>>;
@group(0) @binding(1) var<storage, read_write> h: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read> nw: array<vec4<f32>>;
@group(0) @binding(3) var<storage, read_write> q: array<u32>;
@group(0) @binding(4) var<storage, read_write> s: array<f32>;
@group(0) @binding(5) var<storage, read> nw2: array<vec4<f32>>;
@group(0) @binding(6) var<uniform> p: P;
var<workgroup> rowx: array<vec4<f32>, 1024>;
var<workgroup> lane_s: array<f32, 16>;
var<workgroup> lane_q: array<f32, 16>;
var<workgroup> smean: array<f32, 4>;
var<workgroup> sk: array<f32, 4>;
var<workgroup> samax: array<f32, 4>;
var<workgroup> red: array<f32, 64>;
fn stats(t: u32) {
  if (t < 16u) {
    let rr = t / 4u;
    let l = t % 4u;
    var sm = 0.0;
    var sq = 0.0;
    for (var i = 0u; i < 256u; i++) {
      let v = rowx[rr * 256u + i][l];
      sm = sm + v;
      sq = xfma(v, v, sq);
    }
    lane_s[t] = sm;
    lane_q[t] = sq;
  }
  workgroupBarrier();
  if (t < 4u) {
    let b = t * 4u;
    let S = keep(lane_s[b] + lane_s[b + 1u]) + keep(lane_s[b + 2u] + lane_s[b + 3u]);
    let Q = keep(lane_q[b] + lane_q[b + 1u]) + keep(lane_q[b + 2u] + lane_q[b + 3u]);
    let mn = S * (1.0 / 1024.0);
    let qn = Q * (1.0 / 1024.0);
    let vr = max(xfma(-mn, mn, qn), 0.0);
    let ve = vr + cbits(0x3727c5acu);
    smean[t] = mn;
    sk[t] = fdiv(1.0, fsqrt(ve));
  }
  workgroupBarrier();
}
fn apply(t: u32, second: bool) {
  var am = array<f32, 4>(0.0, 0.0, 0.0, 0.0);
  for (var e = t; e < 1024u; e += 64u) {
    let rr = e / 256u;
    let c = e % 256u;
    let v = rowx[e];
    var w: vec4<f32>;
    var b: vec4<f32>;
    if (second) { w = nw2[p.w2 / 4u + c]; b = nw2[p.b2 / 4u + c]; } else { w = nw[p.w1 / 4u + c]; b = nw[p.b1 / 4u + c]; }
    let d = v - smean[rr];
    let dk = d * sk[rr];
    let yv = xfma4(dk, w, b);
    rowx[e] = yv;
    am[rr] = max(am[rr], max(max(abs(yv.x), abs(yv.y)), max(abs(yv.z), abs(yv.w))));
  }
  for (var rr = 0u; rr < 4u; rr++) {
    red[t] = am[rr];
    workgroupBarrier();
    for (var st = 32u; st > 0u; st >>= 1u) {
      if (t < st) { red[t] = max(red[t], red[t + st]); }
      workgroupBarrier();
    }
    if (t == 0u) { samax[rr] = red[0]; }
    workgroupBarrier();
  }
}
@compute @workgroup_size(64)
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_index) t: u32) {
  KZ = p.z;
  let r0 = wg.x * 4u;
  let mode = p.mode & 3u;
  for (var e = t; e < 1024u; e += 64u) {
    let at = r0 * 256u + e;
    var v = x[at];
    if (p.a != 0.0) {
      let hv = h[at];
      var ah = hv;
      if (p.a != 1.0) { ah = hv * p.a; }
      v = v + ah;
      if (mode == 0u) { x[at] = v; }
    }
    rowx[e] = v;
  }
  workgroupBarrier();
  stats(t);
  apply(t, false);
  for (var e = t; e < 1024u; e += 64u) { if (mode == 0u) { h[r0 * 256u + e] = rowx[e]; } else { x[r0 * 256u + e] = rowx[e]; } }
  workgroupBarrier();
  if (mode == 1u) {
    stats(t);
    apply(t, true);
    for (var e = t; e < 1024u; e += 64u) { h[r0 * 256u + e] = rowx[e]; }
  }
  for (var e = t; e < 1024u; e += 64u) {
    let rr = e / 256u;
    let inv = qinv(samax[rr]);
    let yv = rowx[e];
    q[r0 * 256u + e] = pack4(q8(yv.x, inv), q8(yv.y, inv), q8(yv.z, inv), q8(yv.w, inv));
    if (e % 256u == 0u) { s[r0 + rr] = qscale(samax[rr]); }
  }
}
`;

export const attq = common + /* wgsl */ `
struct P { F: u32, frames: u32, KP: u32, heads: u32, T: u32, Tk: u32, z: u32 }
@group(0) @binding(0) var<storage, read> qkv: array<f32>;
@group(0) @binding(1) var<storage, read> u: array<f32>;
@group(0) @binding(2) var<storage, read> vv: array<f32>;
@group(0) @binding(3) var<storage, read> rel: array<f32>;
@group(0) @binding(4) var<storage, read_write> c8: array<u32>;
@group(0) @binding(5) var<storage, read_write> cs: array<f32>;
@group(0) @binding(6) var<uniform> p: P;
@group(0) @binding(7) var<storage, read> wins: array<vec4<u32>>;
const D = 128u;
var<workgroup> red: array<f32, 32>;
@compute @workgroup_size(32)
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_index) l: u32) {
  KZ = p.z;
  let row = wg.x;
  let h = wg.y;
  let W = p.heads * D;
  let win = wins[wg.z];
  let R0 = win.x;
  let T = win.y;
  let Tk = win.z;
  let KP = win.w;
  if (row >= 5u * KP) { return; }
  let base = wg.z * p.heads * 5u * p.KP + h * 5u * KP + row;
  var kind = 0u;
  var live = false;
  var src = 0u;
  if (row < KP) { kind = 0u; live = row < Tk; src = (R0 + row) * 3u * W + W + h * D; }
  else if (row < 3u * KP) { kind = 1u; let c = row - KP; live = c + 1u < T + Tk; src = (p.F - T + c) * W + h * D; }
  else if (row < 4u * KP) { kind = 2u; let i = row - 3u * KP; live = i < T; src = (R0 + i) * 3u * W + h * D; }
  else { kind = 3u; let i = row - 4u * KP; live = i < T; src = (R0 + i) * 3u * W + h * D; }
  var v: array<f32, 4>;
  var amax = 0.0;
  for (var k = 0u; k < 4u; k++) {
    let d = l * 4u + k;
    var xv = 0.0;
    if (live) {
      if (kind == 1u) { xv = rel[src + d]; } else { xv = qkv[src + d]; }
      if (kind == 2u) { xv = xv + u[h * D + d]; }
      if (kind == 3u) { xv = xv + vv[h * D + d]; }
    }
    v[k] = xv;
    amax = max(amax, abs(xv));
  }
  red[l] = amax;
  workgroupBarrier();
  for (var st = 16u; st > 0u; st >>= 1u) {
    if (l < st) { red[l] = max(red[l], red[l + st]); }
    workgroupBarrier();
  }
  let am = red[0];
  let inv = qinv(am);
  if (live) { c8[base * 32u + l] = pack4(q8(v[0], inv), q8(v[1], inv), q8(v[2], inv), q8(v[3], inv)); }
  else { c8[base * 32u + l] = 0u; }
  if (l == 0u) { cs[base * 4u] = select(0.0, qscale(am), live); }
}
`;

export const attn = common + /* wgsl */ `
struct P { frames: u32, scale: f32, KP: u32, heads: u32, T: u32, Tk: u32, z: u32 }
@group(0) @binding(0) var<storage, read> qkv: array<f32>;
@group(0) @binding(1) var<storage, read> c8: array<u32>;
@group(0) @binding(2) var<storage, read> cs: array<f32>;
@group(0) @binding(3) var<storage, read_write> o: array<f32>;
@group(0) @binding(4) var<uniform> p: P;
@group(0) @binding(5) var<storage, read> wins: array<vec4<u32>>;
const D = 128u;
const QB = 16u;
const KMAX = 192u;
var<workgroup> S: array<f32, 3072>;
var<workgroup> qq: array<u32, 1024>;
var<workgroup> red: array<f32, 128>;
var<workgroup> smx: array<f32, 16>;
var<workgroup> stot: array<f32, 16>;
fn score(qrow: u32, kw: ptr<function, array<u32, 32>>, sb: f32, qs: u32) -> f32 {
  var a = 0;
  for (var w = 0u; w < 32u; w++) { a += dot4I8Packed(qq[qrow * 32u + w], (*kw)[w]); }
  let sc = sb * cs[qs * 4u];
  return xfma(f32(a), sc, 0.0);
}
@compute @workgroup_size(256)
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_index) t: u32) {
  KZ = p.z;
  let i0 = wg.x * QB;
  let h = wg.y;
  let W = p.heads * D;
  let win = wins[wg.z];
  let R0 = win.x;
  let T = win.y;
  let Tk = win.z;
  let KP = win.w;
  if (i0 >= T) { return; }
  let hb = wg.z * p.heads * 5u * p.KP + h * 5u * KP;
  for (var e = t; e < 2u * QB * 32u; e += 256u) {
    let which = e / (QB * 32u);
    let r = (e / 32u) % QB;
    let w = e % 32u;
    qq[e] = c8[(hb + (3u + which) * KP + i0 + r) * 32u + w];
  }
  workgroupBarrier();
  if (t < Tk) {
    let kr = hb + t;
    var kw: array<u32, 32>;
    for (var w = 0u; w < 32u; w++) { kw[w] = c8[kr * 32u + w]; }
    let sk = cs[kr * 4u];
    for (var r = 0u; r < QB; r++) {
      let i = i0 + r;
      if (i >= T) { break; }
      S[r * KMAX + t] = score(r, &kw, sk, hb + 3u * KP + i);
    }
  }
  workgroupBarrier();
  let iend = min(i0 + QB, T);
  let c0 = T - iend;
  let c1 = T - 1u - i0 + Tk;
  for (var c = c0 + t; c < c1; c += 256u) {
    let pr = hb + KP + c;
    var rw: array<u32, 32>;
    for (var w = 0u; w < 32u; w++) { rw[w] = c8[pr * 32u + w]; }
    let sr = cs[pr * 4u];
    for (var r = 0u; r < QB; r++) {
      let i = i0 + r;
      if (i >= T) { break; }
      let j = i32(c) - i32(T - 1u - i);
      if (j < 0 || j >= i32(Tk)) { continue; }
      let pp = score(QB + r, &rw, sr, hb + 4u * KP + i);
      let xv = (S[r * KMAX + u32(j)] + pp) * p.scale;
      S[r * KMAX + u32(j)] = xv;
    }
  }
  workgroupBarrier();
  let JL = Tk & ~3u;
  if (t < QB * 8u) {
    let r = t / 8u;
    let l = t % 8u;
    var mx = bitcast<f32>(0xff800000u | (p.T & 0u));
    for (var j = l; j < Tk; j += 8u) { mx = max(mx, S[r * KMAX + j]); }
    red[t] = mx;
  }
  workgroupBarrier();
  if (t < QB) {
    var mx = red[t * 8u];
    for (var l = 1u; l < 8u; l++) { mx = max(mx, red[t * 8u + l]); }
    smx[t] = mx;
  }
  workgroupBarrier();
  if (t < QB * 8u) {
    let r = t / 8u;
    let l = t % 8u;
    let mx = smx[r];
    var acc = 0.0;
    if (l < 4u) {
      for (var j = l; j < JL; j += 4u) {
        let d = S[r * KMAX + j] - mx;
        let e = vexpm(d);
        S[r * KMAX + j] = e;
        acc = acc + e;
      }
    }
    red[t] = acc;
  }
  workgroupBarrier();
  if (t < QB) {
    let b8 = t * 8u;
    var total = keep(red[b8] + red[b8 + 1u]) + keep(red[b8 + 2u] + red[b8 + 3u]);
    for (var j = JL; j < Tk; j++) {
      let d = S[t * KMAX + j] - smx[t];
      let e = vexpcrm(d);
      S[t * KMAX + j] = e;
      total = total + e;
    }
    stot[t] = total;
  }
  workgroupBarrier();
  for (var e = t; e < QB * KMAX; e += 256u) {
    let r = e / KMAX;
    let j = e % KMAX;
    if (j >= Tk) { continue; }
    let total = stot[r];
    if (j < JL) { let inv = fdiv(1.0, total); S[e] = S[e] * inv; } else { S[e] = fdiv(S[e], total); }
  }
  workgroupBarrier();
  let d = t % D;
  let r0 = t / D;
  var c: array<f32, 8>;
  let vb = R0 * 3u * W + 2u * W + h * D + d;
  for (var j = 0u; j < Tk; j++) {
    let v = qkv[vb + j * 3u * W];
    for (var k = 0u; k < 8u; k++) { c[k] = xfma(S[(r0 + 2u * k) * KMAX + j], v, c[k]); }
  }
  for (var k = 0u; k < 8u; k++) {
    let i = i0 + r0 + 2u * k;
    if (i < T) { o[(R0 + i) * W + h * D + d] = c[k]; }
  }
}
`;

export const glu = common + /* wgsl */ `
struct P { W: u32, n: u32, z: u32 }
@group(0) @binding(0) var<storage, read> x: array<f32>;
@group(0) @binding(1) var<storage, read_write> g: array<f32>;
@group(0) @binding(2) var<uniform> p: P;
@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) gid: vec3<u32>, @builtin(num_workgroups) nw: vec3<u32>) {
  KZ = p.z;
  let i = gid.x + gid.y * nw.x * 256u;
  if (i >= p.n) { return; }
  let m = i / p.W;
  let c = i % p.W;
  g[i] = mul_sig(x[m * 2u * p.W + c], x[m * 2u * p.W + p.W + c]);
}
`;

export const conv = common + /* wgsl */ `
struct P { T: u32, K: u32, z: u32, r0: u32 }
@group(0) @binding(0) var<storage, read> x: array<f32>;
@group(0) @binding(1) var<storage, read> dw: array<f32>;
@group(0) @binding(2) var<storage, read> db: array<f32>;
@group(0) @binding(3) var<storage, read_write> q: array<u32>;
@group(0) @binding(4) var<storage, read_write> s: array<f32>;
@group(0) @binding(5) var<uniform> p: P;
@group(0) @binding(6) var<storage, read> wins: array<vec4<u32>>;
const W = 1024u;
var<workgroup> red: array<f32, 256>;
var<workgroup> codes: array<i32, 1024>;
@compute @workgroup_size(256)
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_index) t: u32) {
  KZ = p.z;
  let tt = wg.x;
  let R0 = wins[wg.y].x;
  let T = wins[wg.y].y;
  if (tt >= T) { return; }
  let pad = i32(p.K) / 2;
  var v: array<f32, 4>;
  var amax = 0.0;
  for (var i = 0u; i < 4u; i++) {
    let c = i * 256u + t;
    var acc = db[c];
    if (tt < T) {
      for (var k = 0; k < i32(p.K); k++) {
        let st = i32(tt) + k - pad;
        if (st >= 0 && st < i32(T)) { acc = xfma(dw[u32(k) * W + c], x[(R0 + u32(st)) * W + c], acc); }
      }
    }
    let yv = mul_sig(acc, acc);
    v[i] = select(0.0, yv, tt < T);
    amax = max(amax, abs(v[i]));
  }
  red[t] = amax;
  workgroupBarrier();
  for (var st = 128u; st > 0u; st >>= 1u) {
    if (t < st) { red[t] = max(red[t], red[t + st]); }
    workgroupBarrier();
  }
  let am = red[0];
  let inv = qinv(am);
  for (var i = 0u; i < 4u; i++) { codes[i * 256u + t] = q8(v[i], inv); }
  workgroupBarrier();
  q[(R0 + tt) * 256u + t] = pack4(codes[4u * t], codes[4u * t + 1u], codes[4u * t + 2u], codes[4u * t + 3u]);
  if (t == 0u) { s[R0 + tt] = qscale(am); }
}
`;

export const qmmf = common + /* wgsl */ `
struct P { M: u32, N: u32, K: u32, ldy: u32, act: u32, hasbias: u32, z: u32 }
@group(0) @binding(0) var<storage, read> a4: array<u32>;
@group(0) @binding(1) var<storage, read> w4: array<u32>;
@group(0) @binding(2) var<storage, read> sa: array<f32>;
@group(0) @binding(3) var<storage, read> sw: array<f32>;
@group(0) @binding(4) var<storage, read> bias: array<f32>;
@group(0) @binding(5) var<storage, read_write> y: array<f32>;
@group(0) @binding(6) var<uniform> p: P;
const BKW = 8u;
const LDV = 9u;
var<workgroup> saf: array<vec4<f32>, 576>;
var<workgroup> swf: array<vec4<f32>, 576>;
@compute @workgroup_size(256)
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_index) t: u32) {
  KZ = p.z;
  let tx = t % 16u;
  let ty = t / 16u;
  let mb0 = wg.x * 64u;
  let nb0 = wg.y * 64u;
  let K4 = p.K / 4u;
  var acc: array<array<i32, 4>, 4>;
  var facc: array<array<f32, 4>, 4>;
  for (var k = 0u; k < K4; k += BKW) {
    workgroupBarrier();
    for (var e = t; e < 64u * BKW; e += 256u) {
      let r = e / BKW;
      let qq = e % BKW;
      saf[r * LDV + qq] = vec4<f32>(unpack4xI8(a4[(mb0 + r) * K4 + k + qq]));
      swf[r * LDV + qq] = vec4<f32>(unpack4xI8(w4[(nb0 + r) * K4 + k + qq]));
    }
    workgroupBarrier();
    for (var qq = 0u; qq < BKW; qq++) {
      var av: array<vec4<f32>, 4>;
      var wv: array<vec4<f32>, 4>;
      for (var i = 0u; i < 4u; i++) { av[i] = saf[(ty + 16u * i) * LDV + qq]; wv[i] = swf[(tx + 16u * i) * LDV + qq]; }
      for (var i = 0u; i < 4u; i++) {
        for (var j = 0u; j < 4u; j++) { facc[i][j] += dot(av[i], wv[j]); }
      }
    }
    if ((k + BKW) % 256u == 0u || k + BKW >= K4) {
      for (var i = 0u; i < 4u; i++) {
        for (var j = 0u; j < 4u; j++) { acc[i][j] += i32(facc[i][j]); facc[i][j] = 0.0; }
      }
    }
  }
  for (var i = 0u; i < 4u; i++) {
    let m = mb0 + ty + 16u * i;
    for (var j = 0u; j < 4u; j++) {
      let n = nb0 + tx + 16u * j;
      let v = f32(acc[i][j]);
      let sc = sw[n] * sa[m];
      var o = xfma(v, sc, select(0.0, bias[n], p.hasbias != 0u));
      if (p.act == 1u) { o = select(0.0, o, o > 0.0); }
      if (m < p.M) { y[m * p.ldy + n] = o; }
    }
  }
}
`;

export function qmmh(BM, BN, TM, TN, S = 16) {
  const NT = (BM / TM) * (BN / TN), BK = 16;
  return /* wgsl */ `enable f16;
struct P { M: u32, N: u32, K: u32, ldy: u32, act: u32, hasbias: u32, z: u32 }
@group(0) @binding(0) var<storage, read> a4: array<u32>;
@group(0) @binding(1) var<storage, read> w4: array<u32>;
@group(0) @binding(2) var<storage, read> sa: array<f32>;
@group(0) @binding(3) var<storage, read> sw: array<f32>;
@group(0) @binding(4) var<storage, read> bias: array<f32>;
@group(0) @binding(5) var<storage, read_write> y: array<vec4<f32>>;
@group(0) @binding(6) var<uniform> p: P;
const BM = ${BM}u; const BN = ${BN}u; const TM = ${TM}u; const TN = ${TN}u; const BK = ${BK}u; const NT = ${NT}u;
var<workgroup> As: array<vec4<f16>, ${BK * BM / 4}>;
var<workgroup> Ws: array<vec4<f16>, ${BK * BN / 4}>;
fn h4(w: u32) -> vec4<f16> { return vec4<f16>(unpack4xI8(w)) * f16(0.0078125); }
@compute @workgroup_size(${NT})
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_index) t: u32) {
  let tn = t % (BN / TN);
  let tm = t / (BN / TN);
  let m0 = wg.x * BM;
  let n0 = wg.y * BN;
  let K4 = p.K / 4u;
  var acc: array<vec4<f32>, ${TM * TN / 4}>;
  for (var k = 0u; k < K4; k += BK / 4u) {
    for (var e = t; e < (BM / 4u) * (BK / 4u); e += NT) {
      let r = (e / (BK / 4u)) * 4u;
      let w = e % (BK / 4u);
      let base = (m0 + r) * K4 + k + w;
      let v0 = h4(a4[base]); let v1 = h4(a4[base + K4]); let v2 = h4(a4[base + 2u * K4]); let v3 = h4(a4[base + 3u * K4]);
      for (var i = 0u; i < 4u; i++) { As[(w * 4u + i) * (BM / 4u) + r / 4u] = vec4<f16>(v0[i], v1[i], v2[i], v3[i]); }
    }
    for (var e = t; e < (BN / 4u) * (BK / 4u); e += NT) {
      let r = (e / (BK / 4u)) * 4u;
      let w = e % (BK / 4u);
      let base = (n0 + r) * K4 + k + w;
      let v0 = h4(w4[base]); let v1 = h4(w4[base + K4]); let v2 = h4(w4[base + 2u * K4]); let v3 = h4(w4[base + 3u * K4]);
      for (var i = 0u; i < 4u; i++) { Ws[(w * 4u + i) * (BN / 4u) + r / 4u] = vec4<f16>(v0[i], v1[i], v2[i], v3[i]); }
    }
    workgroupBarrier();
    var hacc: array<vec4<f16>, ${TM * TN / 4}>;
    for (var kk = 0u; kk < BK; kk++) {
      if (kk % ${S}u == 0u && kk > 0u) {
        for (var i = 0u; i < ${TM * TN / 4}u; i++) { acc[i] += vec4<f32>(hacc[i]); hacc[i] = vec4<f16>(0.0); }
      }
      var av: array<vec4<f16>, ${TM / 4}>;
      var wv: array<vec4<f16>, ${TN / 4}>;
      for (var i = 0u; i < TM / 4u; i++) { av[i] = As[kk * (BM / 4u) + tm * (TM / 4u) + i]; }
      for (var j = 0u; j < TN / 4u; j++) { wv[j] = Ws[kk * (BN / 4u) + tn * (TN / 4u) + j]; }
      for (var i = 0u; i < TM; i++) {
        let a = vec4<f16>(av[i / 4u][i % 4u]);
        for (var j = 0u; j < TN / 4u; j++) { hacc[i * (TN / 4u) + j] = fma(a, wv[j], hacc[i * (TN / 4u) + j]); }
      }
    }
    for (var i = 0u; i < ${TM * TN / 4}u; i++) { acc[i] += vec4<f32>(hacc[i]); }
    workgroupBarrier();
  }
  for (var i = 0u; i < TM; i++) {
    let m = m0 + tm * TM + i;
    if (m >= p.M) { break; }
    for (var j = 0u; j < TN / 4u; j++) {
      let n = n0 + tn * TN + j * 4u;
      let sc = vec4<f32>(sw[n], sw[n + 1u], sw[n + 2u], sw[n + 3u]) * (sa[m] * 16384.0);
      var b = vec4<f32>(0.0);
      if (p.hasbias != 0u) { b = vec4<f32>(bias[n], bias[n + 1u], bias[n + 2u], bias[n + 3u]); }
      var o = fma(acc[i * (TN / 4u) + j], sc, b);
      if (p.act == 1u) { o = max(o, vec4<f32>(0.0)); }
      y[(m * p.ldy + n) / 4u] = o;
    }
  }
}`;
}

export function qmmx(BM, BN, TM, TN, H16 = false, BK = 16, SHORT = false) {
  const NT = (BM / TM) * (BN / TN), T = H16 ? "f16" : "f32";
  return (H16 ? "enable f16;\n" : "") + common + /* wgsl */ `
struct P { M: u32, N: u32, K: u32, ldy: u32, act: u32, hasbias: u32, z: u32 }
@group(0) @binding(0) var<storage, read> a4: array<u32>;
@group(0) @binding(1) var<storage, read> w4: array<u32>;
@group(0) @binding(2) var<storage, read> sa: array<f32>;
@group(0) @binding(3) var<storage, read> sw: array<f32>;
@group(0) @binding(4) var<storage, read> bias: array<f32>;
@group(0) @binding(5) var<storage, read_write> y: array<f32>;
@group(0) @binding(6) var<uniform> p: P;
const BM = ${BM}u; const BN = ${BN}u; const TM = ${TM}u; const TN = ${TN}u; const BK = ${BK}u; const NT = ${NT}u;
var<workgroup> As: array<vec4<${T}>, ${BK * BM / 4}>;
var<workgroup> Ws: array<vec4<${T}>, ${BK * BN / 4}>;
fn c4(w: u32) -> vec4<${T}> { return vec4<${T}>(unpack4xI8(w)); }
@compute @workgroup_size(${NT})
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_index) t: u32) {
  KZ = p.z;
  let tn = t % (BN / TN);
  let tm = t / (BN / TN);
  let m0 = wg.x * BM;
  let n0 = wg.y * BN;
  let K4 = p.K / 4u;
  var acc: array<vec4<f32>, ${TM * TN / 4}>;
  ${SHORT ? "" : `var iacc: array<vec4<i32>, ${TM * TN / 4}>;`}
  for (var k = 0u; k < K4; k += BK / 4u) {
    for (var e = t; e < (BM / 4u) * (BK / 4u); e += NT) {
      let r = (e / (BK / 4u)) * 4u;
      let w = e % (BK / 4u);
      let base = (m0 + r) * K4 + k + w;
      let v0 = c4(a4[base]); let v1 = c4(a4[base + K4]); let v2 = c4(a4[base + 2u * K4]); let v3 = c4(a4[base + 3u * K4]);
      for (var i = 0u; i < 4u; i++) { As[(w * 4u + i) * (BM / 4u) + r / 4u] = vec4<${T}>(v0[i], v1[i], v2[i], v3[i]); }
    }
    for (var e = t; e < (BN / 4u) * (BK / 4u); e += NT) {
      let r = (e / (BK / 4u)) * 4u;
      let w = e % (BK / 4u);
      let base = (n0 + r) * K4 + k + w;
      let v0 = c4(w4[base]); let v1 = c4(w4[base + K4]); let v2 = c4(w4[base + 2u * K4]); let v3 = c4(w4[base + 3u * K4]);
      for (var i = 0u; i < 4u; i++) { Ws[(w * 4u + i) * (BN / 4u) + r / 4u] = vec4<${T}>(v0[i], v1[i], v2[i], v3[i]); }
    }
    workgroupBarrier();
    for (var kk = 0u; kk < BK; kk++) {
      var av: array<vec4<f32>, ${TM / 4}>;
      var wv: array<vec4<f32>, ${TN / 4}>;
      for (var i = 0u; i < TM / 4u; i++) { av[i] = vec4<f32>(As[kk * (BM / 4u) + tm * (TM / 4u) + i]); }
      for (var j = 0u; j < TN / 4u; j++) { wv[j] = vec4<f32>(Ws[kk * (BN / 4u) + tn * (TN / 4u) + j]); }
      for (var i = 0u; i < TM; i++) {
        let a = vec4<f32>(av[i / 4u][i % 4u]);
        for (var j = 0u; j < TN / 4u; j++) { acc[i * (TN / 4u) + j] = fma(a, wv[j], acc[i * (TN / 4u) + j]); }
      }
    }
    workgroupBarrier();
    ${SHORT ? "" : `if ((k + BK / 4u) % 256u == 0u || k + BK / 4u >= K4) {
      for (var i = 0u; i < ${TM * TN / 4}u; i++) { iacc[i] += vec4<i32>(acc[i]); acc[i] = vec4<f32>(0.0); }
    }`}
  }
  for (var i = 0u; i < TM; i++) {
    let m = m0 + tm * TM + i;
    if (m >= p.M) { break; }
    for (var j = 0u; j < TN; j++) {
      let n = n0 + tn * TN + j;
      let v = ${SHORT ? "acc" : "f32(iacc"}[i * (TN / 4u) + j / 4u][j % 4u]${SHORT ? "" : ")"};
      let sc = sw[n] * sa[m];
      var o = xfma(v, sc, select(0.0, bias[n], p.hasbias != 0u));
      if (p.act == 1u) { o = select(0.0, o, o > 0.0); }
      y[m * p.ldy + n] = o;
    }
  }
}`;
}

export function qmmu(BM, BN, TM, TN, H16 = false, BK = 16, PF = false) {
  const NT = (BM / TM) * (BN / TN), T = H16 ? "f16" : "f32", R = TM, C = TN / 4;
  const id = (i, j) => `${i}_${j}`;
  const decl = [], flush = [], inner = [], epi = [];
  for (let i = 0; i < R; i++) for (let j = 0; j < C; j++) {
    decl.push(`var c${id(i, j)} = vec4<f32>(0.0); var d${id(i, j)} = vec4<i32>(0);`);
    flush.push(`d${id(i, j)} += vec4<i32>(c${id(i, j)}); c${id(i, j)} = vec4<f32>(0.0);`);
  }
  const LA = (BM / 4) * (BK / 4) / NT, LW = (BN / 4) * (BK / 4) / NT;
  if (!Number.isInteger(LA) || !Number.isInteger(LW) || LA < 1 || LW < 1) throw new Error(`qmmu ${BM}x${BN}x${TM}x${TN} BK ${BK}: the tile's words don't divide over ${NT} invocations`);
  const fetchDecl = [], fetch = [], store = [], loadNow = [];
  for (const [X, L, src, B, S] of [["A", LA, "a4", "m0", "As"], ["W", LW, "w4", "n0", "Ws"]]) {
    const D = X === "A" ? "BM" : "BN";
    for (let s = 0; s < L; s++) {
      const e = `(t + ${s}u * NT)`, r = `((${e} / (BK / 4u)) * 4u)`, w = `(${e} % (BK / 4u))`;
      const base = `((${B} + ${r}) * K4 + k + ${w})`;
      fetchDecl.push(`var f${X}${s}: vec4<u32>;`);
      fetch.push(`f${X}${s} = vec4<u32>(${src}[${base}], ${src}[${base} + K4], ${src}[${base} + 2u * K4], ${src}[${base} + 3u * K4]);`);
      const st = (v) => `{ let v0 = c4(${v}.x); let v1 = c4(${v}.y); let v2 = c4(${v}.z); let v3 = c4(${v}.w);
      for (var i = 0u; i < 4u; i++) { ${S}[(${w} * 4u + i) * (${D} / 4u) + ${r} / 4u] = vec4<${T}>(v0[i], v1[i], v2[i], v3[i]); } }`;
      store.push(st(`f${X}${s}`));
      loadNow.push(`{ let g = vec4<u32>(${src}[${base}], ${src}[${base} + K4], ${src}[${base} + 2u * K4], ${src}[${base} + 3u * K4]); ${st("g")} }`);
    }
  }
  for (let i = 0; i < R / 4; i++) inner.push(`let a${i} = vec4<f32>(As[kk * (BM / 4u) + tm * ${R / 4}u + ${i}u]);`);
  for (let j = 0; j < C; j++) inner.push(`let w${j} = vec4<f32>(Ws[kk * (BN / 4u) + tn * ${C}u + ${j}u]);`);
  for (let i = 0; i < R; i++) for (let j = 0; j < C; j++) inner.push(`c${id(i, j)} = fma(vec4<f32>(a${i >> 2}[${i & 3}]), w${j}, c${id(i, j)});`);
  for (let i = 0; i < R; i++) {
    epi.push(`{ let m = m0 + tm * TM + ${i}u; if (m < p.M) {`);
    for (let j = 0; j < C; j++) for (let l = 0; l < 4; l++) {
      epi.push(`{ let n = n0 + tn * TN + ${4 * j + l}u; var o = xfma(f32(d${id(i, j)}[${l}]), sw[n] * sa[m], select(0.0, bias[n], p.hasbias != 0u));
        if (p.act == 1u) { o = select(0.0, o, o > 0.0); } y[m * p.ldy + n] = o; }`);
    }
    epi.push(`} }`);
  }
  return (H16 ? "enable f16;\n" : "") + common + /* wgsl */ `
struct P { M: u32, N: u32, K: u32, ldy: u32, act: u32, hasbias: u32, z: u32 }
@group(0) @binding(0) var<storage, read> a4: array<u32>;
@group(0) @binding(1) var<storage, read> w4: array<u32>;
@group(0) @binding(2) var<storage, read> sa: array<f32>;
@group(0) @binding(3) var<storage, read> sw: array<f32>;
@group(0) @binding(4) var<storage, read> bias: array<f32>;
@group(0) @binding(5) var<storage, read_write> y: array<f32>;
@group(0) @binding(6) var<uniform> p: P;
const BM = ${BM}u; const BN = ${BN}u; const TM = ${TM}u; const TN = ${TN}u; const BK = ${BK}u; const NT = ${NT}u;
var<workgroup> As: array<vec4<${T}>, ${BK * BM / 4}>;
var<workgroup> Ws: array<vec4<${T}>, ${BK * BN / 4}>;
fn c4(w: u32) -> vec4<${T}> { return vec4<${T}>(unpack4xI8(w)); }
@compute @workgroup_size(${NT})
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_index) t: u32) {
  KZ = p.z;
  let tn = t % (BN / TN);
  let tm = t / (BN / TN);
  let m0 = wg.x * BM;
  let n0 = wg.y * BN;
  let K4 = p.K / 4u;
  ${decl.join("\n  ")}
  ${PF ? fetchDecl.join("\n  ") + "\n  { let k = 0u;\n  " + fetch.join("\n  ") + "\n  }" : ""}
  for (var k = 0u; k < K4; k += BK / 4u) {
${PF ? store.join("\n    ") : loadNow.join("\n    ")}
    workgroupBarrier();
    ${PF ? "if (k + BK / 4u < K4) {\n      " + fetch.map((l) => l.replace(/\bk\b/g, "(k + BK / 4u)")).join("\n      ") + "\n    }" : ""}
    for (var kk = 0u; kk < BK; kk++) {
      ${inner.join("\n      ")}
    }
    workgroupBarrier();
    if ((k + BK / 4u) % 256u == 0u || k + BK / 4u >= K4) {
      ${flush.join("\n      ")}
    }
  }
  ${epi.join("\n  ")}
}`;
}

export function qmmp(BM, BN, TM, TN, BK = 16, PF = false) {
  let s = qmmu(BM, BN, TM, TN, false, BK, PF);
  const swap = (a, b) => { if (!s.includes(a)) throw new Error(`qmmp: no "${a}" in qmmu`); s = s.split(a).join(b); };
  swap(`var<workgroup> As: array<vec4<f32>, `, `var<workgroup> As: array<u32, `);
  swap(`var<workgroup> Ws: array<vec4<f32>, `, `var<workgroup> Ws: array<u32, `);
  swap(`fn c4(w: u32) -> vec4<f32> { return vec4<f32>(unpack4xI8(w)); }`, `fn c4(w: u32) -> vec4<i32> { return unpack4xI8(w); }`);
  swap(`= vec4<f32>(v0[i], v1[i], v2[i], v3[i]);`, `= pack4xI8(vec4<i32>(v0[i], v1[i], v2[i], v3[i]));`);
  s = s.replace(/vec4<f32>\((As|Ws)\[([^\]]*)\]\)/g, "vec4<f32>(unpack4xI8($1[$2]))");
  return s;
}

export const sub0 = common + /* wgsl */ `
struct P { n: u32, mels: u32, C: u32, inOff: u32, outRow: u32, m2: u32, m1: u32, n1: u32, z: u32 }
@group(0) @binding(0) var<storage, read> mel: array<f32>;
@group(0) @binding(1) var<storage, read> w0: array<f32>;
@group(0) @binding(2) var<storage, read> b0: array<f32>;
@group(0) @binding(3) var<storage, read> wd: array<f32>;
@group(0) @binding(4) var<storage, read> bd: array<f32>;
@group(0) @binding(5) var<storage, read_write> o: array<f32>;
@group(0) @binding(6) var<uniform> p: P;
@compute @workgroup_size(64)
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_index) l: u32) {
  KZ = p.z;
  let r = wg.x;
  let t2 = i32(r / p.m2);
  let f2 = i32(r % p.m2);
  let c = wg.y * 64u + l;
  if (c >= p.C) { return; }
  var acc = bd[c];
  for (var kt = 0; kt < 3; kt++) {
    let st = 2 * t2 + kt - 1;
    if (st < 0 || st >= i32(p.n1)) { continue; }
    for (var kf = 0; kf < 3; kf++) {
      let sf = 2 * f2 + kf - 1;
      if (sf < 0 || sf >= i32(p.m1)) { continue; }
      var a = b0[c];
      for (var k = 0; k < 9; k++) {
        let mt = 2 * st + k / 3 - 1;
        let mf = 2 * sf + k % 3 - 1;
        var v = 0.0;
        if (mt >= 0 && mt < i32(p.n) && mf >= 0 && mf < i32(p.mels)) { v = mel[p.inOff + u32(mt) * p.mels + u32(mf)]; }
        a = xfma(w0[u32(k) * p.C + c], v, a);
      }
      a = select(0.0, a, a > 0.0);
      acc = xfma(wd[u32(kt * 3 + kf) * p.C + c], a, acc);
    }
  }
  o[(p.outRow + r) * p.C + c] = acc;
}
`;

export const subdw = common + /* wgsl */ `
struct P { T: u32, F: u32, C: u32, inRow: u32, outRow: u32, F2: u32, z: u32 }
@group(0) @binding(0) var<storage, read> x: array<f32>;
@group(0) @binding(1) var<storage, read> w: array<f32>;
@group(0) @binding(2) var<storage, read> b: array<f32>;
@group(0) @binding(3) var<storage, read_write> o: array<f32>;
@group(0) @binding(4) var<uniform> p: P;
@compute @workgroup_size(64)
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_index) l: u32) {
  KZ = p.z;
  let r = wg.x;
  let t = i32(r / p.F2);
  let f = i32(r % p.F2);
  let c = wg.y * 64u + l;
  if (c >= p.C) { return; }
  var acc = b[c];
  for (var kt = 0; kt < 3; kt++) {
    let st = 2 * t + kt - 1;
    if (st < 0 || st >= i32(p.T)) { continue; }
    for (var kf = 0; kf < 3; kf++) {
      let sf = 2 * f + kf - 1;
      if (sf < 0 || sf >= i32(p.F)) { continue; }
      acc = xfma(w[u32(kt * 3 + kf) * p.C + c], x[(p.inRow + u32(st) * p.F + u32(sf)) * p.C + c], acc);
    }
  }
  o[(p.outRow + r) * p.C + c] = acc;
}
`;

export const subflat = /* wgsl */ `
struct P { C: u32, m3: u32, inRow: u32, outRow: u32, z: u32 }
@group(0) @binding(0) var<storage, read> x: array<f32>;
@group(0) @binding(1) var<storage, read_write> o: array<f32>;
@group(0) @binding(2) var<uniform> p: P;
@compute @workgroup_size(64)
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_index) l: u32) {
  let t = wg.x;
  let i = wg.y * 64u + l;
  if (i >= p.C * p.m3) { return; }
  let c = i / p.m3;
  let fr = i % p.m3;
  o[(p.outRow + t) * p.C * p.m3 + i] = x[(p.inRow + t * p.m3 + fr) * p.C + c];
}
`;

export const quantS = common + /* wgsl */ `
struct P { K: u32, ldx: u32, silu: u32, xoff: u32, z: u32, rows: u32 }
@group(0) @binding(0) var<storage, read> x: array<f32>;
@group(0) @binding(1) var<storage, read_write> q: array<u32>;
@group(0) @binding(2) var<storage, read_write> s: array<f32>;
@group(0) @binding(3) var<uniform> p: P;
var<workgroup> red: array<f32, 64>;
@compute @workgroup_size(64)
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_index) t: u32) {
  KZ = p.z;
  let m = wg.y * 65535u + wg.x;
  if (m >= p.rows) { return; }
  let e = p.K / 64u;
  let base = p.xoff + m * p.ldx + t * e;
  var v: array<f32, 16>;
  var amax = 0.0;
  for (var i = 0u; i < e; i++) {
    var a = x[base + i];
    if (p.silu != 0u) { a = silu_q(a); }
    v[i] = a;
    amax = max(amax, abs(a));
  }
  red[t] = amax;
  workgroupBarrier();
  for (var st = 32u; st > 0u; st >>= 1u) {
    if (t < st) { red[t] = max(red[t], red[t + st]); }
    workgroupBarrier();
  }
  let am = red[0];
  let inv = qinv(am);
  for (var i = 0u; i < e; i += 4u) {
    q[(m * p.K + t * e + i) / 4u] = pack4(q8(v[i], inv), q8(v[i + 1u], inv), q8(v[i + 2u], inv), q8(v[i + 3u], inv));
  }
  if (t == 0u) { s[m] = qscale(am); }
}
`;
