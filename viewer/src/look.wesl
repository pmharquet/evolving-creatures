// How everything on stage is lit and colored.

import bevy_pbr::render::{
    forward_io::{Vertex, VertexOutput},
    mesh_functions::{get_local_from_world, get_world_from_local, mesh_normal_local_to_world},
    mesh_view_bindings::{globals, view},
    shadows::fetch_directional_shadow,
    view_transformations::position_world_to_clip,
};

struct Look {
    tint: vec4<f32>, // of the grass: where the creature is, and how far it reaches
    sun: vec3<f32>, // where it is
    corner: vec2<f32>, // of the map of heights
    cell: f32,
    low: vec2<f32>, // the ground ends there, on each side
    high: vec2<f32>,
    feet: array<vec4<f32>, 24>, // for each block: start and radius, end and half height
}
@group(constants::MATERIAL_BIND_GROUP) @binding(0) var<uniform> look: Look;
@group(constants::MATERIAL_BIND_GROUP) @binding(1) var map: texture_2d<f32>; // ground, water

const PI = 3.14159265;
const SUN = vec3(1.36, 1.22, 0.96);
const SQUARE = 0.5; // m, as in `scene.rs`
const WIND = vec2(0.83, -0.56);
// Grass, in meters. The first four as in `grass.rs`.
const NEAR = 0.9; // up to there, every blade is drawn
const FALL = 1.3; // how fast they get fewer beyond
const FAR = 14.0;
const TALL = 0.039;
const HALF = 0.0029; // width

/// A random number for each pair of whole numbers: `pcg2d`, from Mark Jarzynski and Marc Olano,
/// "Hash Functions for GPU Rendering", JCGT 9(3), 2020, https://jcgt.org/published/0009/03/02/.
/// The usual sine would differ between neighbors by a rounding, and show seams.
fn hash(p: vec2<f32>) -> f32 {
    var v = bitcast<vec2<u32>>(vec2<i32>(p)) * 1664525u + 1013904223u;
    v.x += v.y * 1664525u;
    v.y += v.x * 1664525u;
    v ^= v >> vec2(16u);
    v.x += v.y * 1664525u;
    v.y += v.x * 1664525u;
    v ^= v >> vec2(16u);
    return f32(v.x >> 8u) / 16777216.0;
}

fn noise(p: vec2<f32>) -> f32 {
    let i = floor(p);
    let f = smoothstep(vec2(0.0), vec2(1.0), p - i);
    let low = mix(hash(i), hash(i + vec2(1.0, 0.0)), f.x);
    let high = mix(hash(i + vec2(0.0, 1.0)), hash(i + vec2(1.0, 1.0)), f.x);
    return mix(low, high, f.y);
}

/// Light from the sky and from the ground.
fn soft(n: vec3<f32>) -> vec3<f32> {
    return mix(vec3(0.22, 0.27, 0.27), vec3(0.62, 0.72, 0.82), 0.5 + 0.5 * n.y);
}

fn sky(d: vec3<f32>) -> vec3<f32> {
    let h = max(d.y, 0.0);
    let glow = pow(max(dot(d, look.sun), 0.0), 6.0);
    let air = mix(vec3(0.50, 0.78, 0.95), vec3(0.09, 0.30, 0.66), 1.0 - exp(-3.2 * h));
    return air + vec3(0.30, 0.22, 0.10) * glow;
}

/// Far things fade into the horizon.
fn haze(color: vec3<f32>, at: vec3<f32>) -> vec3<f32> {
    let way = at - view.world_position;
    let distance = length(way);
    let share = 1.0 - exp(-0.005 * max(distance - 4.0, 0.0));
    return mix(color, sky(vec3(way.x, 0.0, way.z) / distance), share);
}

/// Filmic curve, from Krzysztof Narkowicz, "ACES Filmic Tone Mapping Curve", 2016.
fn tone(color: vec3<f32>) -> vec3<f32> {
    let c = 0.92 * color;
    return saturate(c * (2.51 * c + 0.03) / (c * (2.43 * c + 0.59) + 0.14));
}

fn finish(color: vec3<f32>, at: vec3<f32>) -> vec4<f32> {
    return vec4(tone(haze(color, at)), 1.0);
}

/// 0 in the shadow, 1 in the sun.
fn sunlit(at: vec3<f32>, n: vec3<f32>, pixel: vec2<f32>) -> f32 {
    let world = vec4(at, 1.0);
    let depth = dot(world, transpose(view.view_from_world)[2]);
    return fetch_directional_shadow(0u, world, n, depth, pixel);
}

/// Height of the ground and of the water. Without a map, everything is level and dry.
fn land(at: vec2<f32>) -> vec2<f32> {
    let last = vec2<i32>(textureDimensions(map)) - 1;
    let p = clamp((vec2(at.x, -at.y) - look.corner) / look.cell, vec2(0.0), vec2<f32>(last));
    let i = vec2<i32>(p);
    let j = min(i + 1, last);
    let f = p - vec2<f32>(i);
    let a = textureLoad(map, i, 0).xy;
    let b = textureLoad(map, vec2(j.x, i.y), 0).xy;
    let c = textureLoad(map, vec2(i.x, j.y), 0).xy;
    let d = textureLoad(map, j, 0).xy;
    return vec2(mix(mix(a.x, b.x, f.x), mix(c.x, d.x, f.x), f.y), max(max(a.y, b.y), max(c.y, d.y)));
}

fn gust(at: vec2<f32>) -> f32 {
    let q = vec2(dot(at, WIND) / 1.5 - 0.35 * globals.time, dot(at, vec2(-WIND.y, WIND.x)) / 4.0);
    return smoothstep(0.35, 0.80, noise(q));
}

/// Which of the two greens: squares of a known size show how far a creature goes.
fn square(at: vec2<f32>) -> f32 {
    let i = floor(at / SQUARE);
    return abs(i.x + i.y) % 2.0;
}

fn green(at: vec2<f32>, pale: f32) -> vec3<f32> {
    let patch_ = noise(at / 2.7) - 0.5;
    let base = mix(vec3(0.040, 0.124, 0.034), vec3(0.058, 0.172, 0.036), pale);
    return base * (1.0 + 0.45 * patch_) * mix(vec3(1.0), vec3(1.26, 1.20, 1.10), gust(at));
}

// ---- bones, muscles, eyes, food ----

@if(!GRASS && !GLASS)
@vertex
fn vertex(in: Vertex) -> VertexOutput {
    var out: VertexOutput;
    out.world_position = get_world_from_local(in.instance_index) * vec4(in.position, 1.0);
    out.position = position_world_to_clip(out.world_position.xyz);
    out.world_normal = mesh_normal_local_to_world(in.normal, in.instance_index);
    @if(VERTEX_UVS_A)
    out.uv = in.uv;
    @if(VERTEX_COLORS)
    out.color = in.color;
    return out;
}

@if(SOLID)
@fragment
fn fragment(in: VertexOutput) -> @location(0) vec4<f32> {
    let at = in.world_position.xyz;
    let n = normalize(in.world_normal);
    let v = normalize(view.world_position - at);
    let r = reflect(-v, n);
    let edge = 1.0 - max(dot(n, v), 0.0);
    var color = look.tint.rgb;
    var shine = 0.0;
    @if(VERTEX_COLORS)
    color *= in.color.rgb;
    // The pole of the ball looks ahead.
    @if(EYE)
    let ahead = cos(PI * in.uv.y);
    @if(EYE)
    color = mix(color, vec3(0.006, 0.008, 0.012), smoothstep(-1.0, 1.0, (ahead - 0.80) / (fwidth(ahead) + 1e-4)));
    @if(EYE)
    shine = 1.2 * smoothstep(0.90, 0.94, dot(r, normalize(look.sun + 0.5 * v)));
    let facing = dot(n, look.sun);
    let key = smoothstep(-0.25, 0.95, facing) * mix(1.0, sunlit(at, n, in.position.xy), smoothstep(-0.05, 0.25, facing));
    let gleam = shine + 0.16 * smoothstep(0.55, 0.92, r.y) * (0.3 + edge) + 0.10 * edge * edge * edge
        + 0.35 * look.tint.a * pow(max(dot(r, look.sun), 0.0), 40.0) * key;
    return finish(color * (soft(n) + SUN * 0.85 * key) + vec3(0.80, 0.90, 1.0) * gleam, at);
}

// ---- blocks: clear walls around the bones ----

struct Wall {
    @builtin(position) position: vec4<f32>,
    @location(0) world: vec3<f32>,
    @location(1) local: vec3<f32>, // m, from the middle of the block
    @location(2) @interpolate(flat) half: vec3<f32>,
    @location(3) @interpolate(flat) normal: vec3<f32>,
    @location(4) @interpolate(flat) world_normal: vec3<f32>,
    @location(5) @interpolate(flat) eye: vec3<f32>,
}

@if(GLASS)
@vertex
fn vertex(in: Vertex) -> Wall {
    var out: Wall;
    let turn = get_world_from_local(in.instance_index);
    let size = vec3(length(turn[0]), length(turn[1]), length(turn[2]));
    let world = turn * vec4(in.position, 1.0);
    out.world = world.xyz;
    out.position = position_world_to_clip(out.world);
    out.local = in.position * size;
    out.half = 0.5 * size;
    out.normal = in.normal;
    out.world_normal = mesh_normal_local_to_world(in.normal, in.instance_index);
    out.eye = (get_local_from_world(in.instance_index) * vec4(view.world_position, 1.0)).xyz * size;
    return out;
}

/// One border of a face: how much of the pixel its line covers, and whether the face beyond it
/// is seen from the front.
@if(GLASS)
fn border(gap: f32, beyond: bool, front: bool) -> vec4<f32> {
    let pixel = fwidth(gap);
    let wide = max(0.0011, 0.9 * pixel);
    let line = 1.0 - smoothstep(wide - 0.5 * pixel, wide + 0.5 * pixel, gap);
    if beyond && front { return vec4(0.62, 0.82, 1.00, 0.55) * vec4(1.0, 1.0, 1.0, line); }
    if beyond || front { return vec4(0.10, 0.30, 0.62, 0.70 * line); }
    return vec4(0.20, 0.42, 0.72, 0.22 * line);
}

@if(GLASS)
@fragment
fn fragment(in: Wall) -> @location(0) vec4<f32> {
    let v = normalize(view.world_position - in.world);
    let front = dot(in.normal, in.eye) > dot(abs(in.normal), in.half);
    let n = select(-in.world_normal, in.world_normal, front);
    let straight = clamp(dot(n, v), 0.0, 1.0);
    let rim = pow(1.0 - straight, 3.0);
    let up = 0.5 + 0.5 * in.world_normal.y;
    let r = reflect(-v, n);
    // The two directions that run along the face.
    let across = select(vec3(1.0, 0.0, 0.0), vec3(0.0, 1.0, 0.0), abs(in.normal.x) > 0.5);
    let along = abs(cross(in.normal, across));
    let gap = vec2(dot(in.half - abs(in.local), across), dot(in.half - abs(in.local), along));
    let beyond = in.eye * sign(in.local) - in.half;
    let least = min(in.half.x, min(in.half.y, in.half.z));
    let near = min(gap.x, gap.y);
    let pixel = fwidth(near);
    let wall = 0.085 * least + 0.0012;
    let thick = 1.0 - smoothstep(wall - pixel, wall + pixel, near);
    var color: vec3<f32>;
    var alpha: f32;
    if front {
        let sheen = 0.30 * smoothstep(0.35, 0.95, r.y);
        let pale = clamp(1.1 * rim + 0.45 * thick + sheen, 0.0, 1.0);
        alpha = 0.065 + 0.32 * rim + 0.10 * thick + 0.10 * sheen;
        color = mix(mix(vec3(0.10, 0.30, 0.62), vec3(0.24, 0.50, 0.84), up), vec3(0.80, 0.92, 1.02), pale);
    } else {
        alpha = 0.10 + 0.09 * rim + 0.05 * thick;
        color = mix(vec3(0.08, 0.26, 0.56), vec3(0.20, 0.44, 0.76), up);
    }
    for (var i = 0; i < 2; i++) {
        let axis = select(along, across, i == 0);
        let line = border(gap[i], dot(beyond, axis) > 0.0, front);
        color = mix(color, line.rgb, line.a);
        alpha = max(alpha, line.a);
    }
    return vec4(tone(haze(color, in.world)) * alpha, alpha);
}

// ---- the ground, under the grass and under the water ----

/// Where the ground is cut: roots, then layers of earth, with a few stones.
@if(GROUND)
fn earth(at: vec3<f32>, deep: f32) -> vec3<f32> {
    let p = vec2(at.x + at.z, at.y);
    let layer = deep + 0.030 * noise(5.0 * vec2(p.x, 0.0)) + 0.012 * noise(23.0 * vec2(p.x, 7.0));
    var color = mix(vec3(0.100, 0.052, 0.024), vec3(0.200, 0.104, 0.046), smoothstep(0.10, 0.16, layer));
    color = mix(color, vec3(0.270, 0.165, 0.082), smoothstep(0.32, 0.36, layer));
    let clods = 0.6 * noise(mat2x2(14.0, 9.0, -9.0, 14.0) * p) + 0.4 * noise(mat2x2(31.0, 47.0, -47.0, 31.0) * p);
    color *= 0.72 + 0.56 * clods;
    let cell = floor(8.0 * p);
    let middle = 0.25 + 0.5 * vec2(hash(cell + 3.0), hash(cell + 7.0));
    let far = length((fract(8.0 * p) - middle) * vec2(0.8, 1.3));
    let stone = step(0.80, hash(cell)) * smoothstep(0.17, 0.13, far) * step(0.08, deep);
    color = mix(color, vec3(0.30, 0.24, 0.17), stone);
    let roots = smoothstep(0.045, 0.030, deep + 0.030 * noise(60.0 * vec2(p.x, 1.0)));
    return mix(color, vec3(0.040, 0.105, 0.030), roots);
}

@if(GROUND)
@fragment
fn fragment(in: VertexOutput) -> @location(0) vec4<f32> {
    let at = in.world_position.xyz;
    let n = normalize(in.world_normal);
    let away = distance(at, view.world_position);
    let pale = mix(0.5, square(at.xz), 1.0 - smoothstep(12.0, 40.0, away));
    // Between the blades it is dark; far away there are too few of them left to cover it.
    var color = green(at.xz, pale) * mix(0.55, 1.0, smoothstep(0.9, 7.0, away));
    let level = land(at.xz).y;
    let sand = vec3(0.30, 0.27, 0.19) * (0.80 + 0.20 * pale) * (0.90 + 0.20 * noise(18.0 * at.xz));
    color = mix(color, sand, smoothstep(level + 0.03, level - 0.01, at.y));
    if n.y < 0.05 { color = earth(at, land(at.xz).x - at.y); }
    let sun = max(dot(n, look.sun), 0.0) * sunlit(at, n, in.position.xy);
    return finish(color * (soft(n) + SUN * sun), at);
}

// ---- grass ----

struct Blade {
    @builtin(position) position: vec4<f32>,
    @location(0) shade: vec3<f32>,
    @location(1) lit: vec3<f32>,
    @location(2) root: vec3<f32>,
    @location(3) world: vec3<f32>,
}

/// position: place in a square meter, and rank between them: the further away, the fewer remain,
/// each one wider. uv: how far up the blade, and to its side. color: four random numbers.
@if(GRASS)
@vertex
fn vertex(in: Vertex) -> Blade {
    var out: Blade;
    let patch_ = get_world_from_local(in.instance_index)[3].xz;
    let turns = floor(4.0 * hash(patch_));
    var q = in.position.xz;
    if turns == 1.0 { q = vec2(q.y, -q.x); }
    if turns == 2.0 { q = -q; }
    if turns == 3.0 { q = vec2(-q.y, q.x); }
    let home = patch_ + q;
    let ground = land(home);
    let own = in.color;
    let root = vec3(home.x, ground.x, home.y);
    let away = distance(root, view.world_position);

    let reach = NEAR * pow(in.position.y, -1.0 / FALL);
    var grown = smoothstep(0.0, 1.0, (reach - away) / (0.28 * reach));
    grown *= 1.0 - smoothstep(0.75 * FAR, FAR, away);
    grown *= smoothstep(ground.y + 0.004, ground.y + 0.03, ground.x);
    if any(home < look.low) || any(home > look.high) { grown = 0.0; }
    if grown < 0.02 {
        out.position = vec4(0.0, 0.0, -1.0, 1.0);
        return out;
    }

    let pale = square(home);
    let blow = gust(home);
    let wild = vec2(cos(2.0 * PI * own.x), sin(2.0 * PI * own.x));
    let comb = vec2(0.24, -0.97) * (2.0 * pale - 1.0);
    var lean = comb * (0.40 + 0.20 * own.z) + wild * 0.22 + WIND * (0.04 + 0.42 * blow);
    lean += 0.04 * vec2(sin(1.3 * globals.time + 6.28 * own.w + 7.0 * home.x), cos(1.1 * globals.time + 6.28 * own.w + 7.0 * home.y));
    var tall = TALL * (0.82 + 0.36 * own.y) * grown;

    // Feet push the blades aside, and none stands higher than what is above it.
    var top = 9.0;
    var dark = 0.0;
    if distance(root, look.tint.xyz) < look.tint.w {
        for (var i = 0; i < 24; i += 2) {
            let a = look.feet[i];
            let b = look.feet[i + 1];
            if a.w <= 0.0 { break; }
            let ab = b.xz - a.xz;
            let ap = root.xz - a.xz;
            let t = clamp(dot(ap, ab) / max(dot(ab, ab), 1e-5), 0.0, 1.0);
            let d = ap - ab * t;
            let r = length(d) + 1e-4;
            let under = mix(a.y, b.y, t) - b.w - root.y;
            let push = (1.0 - smoothstep(a.w, a.w + 0.06, r)) * (1.0 - smoothstep(0.0, 0.05, under));
            lean += 1.4 * push * d / r;
            tall *= 1.0 - 0.35 * push;
            top = min(top, mix(max(under, 0.003), 9.0, smoothstep(0.85 * a.w, a.w + 0.02, r)));
            dark = max(dark, (1.0 - smoothstep(0.6 * a.w, a.w + 0.05, r)) * (1.0 - smoothstep(0.02, 0.20, under)));
        }
    }

    let t = in.uv.x;
    let bend = min(length(lean), 0.94);
    let tip = normalize(lean) * tall * bend;
    let up = min(tall * (1.0 - 0.5 * bend * bend), top);
    var half = HALF * abs(in.uv.y) * (0.80 + 0.40 * own.w) * pow(max(away / NEAR, 1.0), 0.62);
    half = max(half, 0.00035 * away * min(1.0, 4.0 * abs(in.uv.y)));
    let sight = normalize(root.xz - view.world_position.xz);
    let across = normalize(vec2(-sight.y, sight.x) + 0.6 * wild);
    var p = root + vec3(tip.x * t * t, up * t * (1.0 + 0.32 * bend * bend * (1.0 - t)), tip.y * t * t);
    p += vec3(across.x, 0.0, across.y) * half * sign(in.uv.y);
    // Cut clean with the ground.
    p.x = clamp(p.x, look.low.x, look.high.x);
    p.z = clamp(p.z, look.low.y, look.high.y);

    // Lit like the ground it stands on, and through when the sun is behind it.
    let e = 0.03;
    let n = normalize(vec3(
        land(home - vec2(e, 0.0)).x - land(home + vec2(e, 0.0)).x,
        2.0 * e,
        land(home - vec2(0.0, e)).x - land(home + vec2(0.0, e)).x,
    ));
    let sun = look.sun;
    let through = pow(max(dot(normalize(root - view.world_position), sun), 0.0), 3.0);
    // From afar a blade is only a speck: it takes the color of the ground.
    let speck = smoothstep(2.0, 9.0, away);
    let color = green(home, pale) * mix(mix(0.62, 1.16, t) * (0.90 + 0.20 * own.w), 1.0, speck);
    out.shade = color * soft(n) * (1.0 - 0.45 * dark);
    out.lit = color * SUN * (max(dot(n, sun), 0.0) * mix(0.80, 1.08, t) + 0.45 * through * t * t * vec3(1.20, 1.0, 0.50));
    out.root = root + n * 0.012;
    out.world = p;
    out.position = position_world_to_clip(p);
    return out;
}

@if(GRASS)
@fragment
fn fragment(in: Blade) -> @location(0) vec4<f32> {
    let sun = sunlit(in.root, vec3(0.0, 1.0, 0.0), in.position.xy);
    return finish(in.shade + in.lit * sun, in.world);
}

// ---- water ----

@if(WATER)
@fragment
fn fragment(in: VertexOutput) -> @location(0) vec4<f32> {
    let at = in.world_position.xyz;
    let deep = at.y - land(at.xz).x;
    let way = at - view.world_position;
    let v = -normalize(way);
    let calm = 1.0 / (1.0 + 0.35 * length(way));
    let time = globals.time;
    let e = 0.02;
    let p = 5.0 * at.xz;
    let slope = vec2(
        noise(p + vec2(e, 0.0) + 0.5 * time * WIND) - noise(p - vec2(e, 0.0) + 0.5 * time * WIND),
        noise(p.yx + vec2(e, 0.0) - 0.4 * time * WIND) - noise(p.yx - vec2(e, 0.0) - 0.4 * time * WIND),
    ) / (2.0 * e);
    let n = normalize(vec3(-0.10 * calm * slope.x, 1.0, -0.10 * calm * slope.y));
    if deep <= 0.0 && in.world_normal.y > 0.5 { discard; }
    let seen_through = deep / max(v.y, 0.25);
    let lit = soft(vec3(0.0, 1.0, 0.0)) + SUN * 0.6 * sunlit(at, vec3(0.0, 1.0, 0.0), in.position.xy);
    let body = vec3(0.010, 0.160, 0.190) * lit;
    // Seen from the side, where a wall cuts it.
    if abs(in.world_normal.y) < 0.5 { return vec4(tone(haze(body, at)) * 0.6, 0.6); }
    let murk = 1.0 - exp(-1.5 * seen_through);
    let mirror = 0.02 + 0.63 * pow(1.0 - saturate(dot(v, n)), 4.0);
    let r = reflect(-v, n);
    let glint = 1.5 * smoothstep(0.992, 0.998, dot(r, look.sun));
    let shore = 0.5 * smoothstep(0.022, 0.0, deep);
    var alpha = max(murk, shore);
    var color = mix(body, vec3(0.62, 0.76, 0.78) * lit, shore);
    let light = 0.80 * sky(vec3(r.x, abs(r.y), r.z)) + SUN * glint;
    color = mix(color * alpha, light, mirror);
    alpha = mix(alpha, 1.0, mirror);
    return vec4(tone(haze(color / alpha, at)) * alpha, alpha);
}

// ---- sky ----

@if(SKY)
@fragment
fn fragment(in: VertexOutput) -> @location(0) vec4<f32> {
    return vec4(tone(sky(normalize(in.world_position.xyz - view.world_position))), 1.0);
}
