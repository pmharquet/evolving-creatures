//! The fruit creatures eat: a ribbed bud, ripe from its green foot to its orange tip, that opens
//! on its seeds. It fills the ball that the simulation counts as food.

use std::f32::consts::{PI, TAU};

use bevy::{
    asset::RenderAssetUsages,
    mesh::{Indices, PrimitiveTopology},
    prelude::*,
};

/// Of the ball it fits in, and what a creature eats at once.
pub const RADIUS: f32 = 0.1;
const RIBS: f32 = 5.0;
const SEEDS: f32 = 5.0;
const ROUND: usize = 100; // points around
const UP: usize = 60;

const GREEN: Vec3 = Vec3::new(0.090, 0.330, 0.020);
const YELLOW: Vec3 = Vec3::new(1.000, 0.560, 0.012);
const ORANGE: Vec3 = Vec3::new(0.960, 0.200, 0.008);
const CREAM: Vec3 = Vec3::new(0.780, 0.720, 0.520);
const SEED: Vec3 = Vec3::new(0.930, 0.210, 0.010);
pub const STALK: LinearRgba = LinearRgba::rgb(0.060, 0.250, 0.022);
const LEAF: Vec3 = Vec3::new(0.035, 0.190, 0.022);

fn ease(from: f32, to: f32, x: f32) -> f32 {
    let t = ((x - from) / (to - from)).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

/// Its girth, from 0 to 1, and its color, at a height from 0 to 1 and an angle.
fn skin(up: f32, angle: f32) -> (f32, Vec3) {
    // Round below, drawn out to a point above.
    let body = up.max(0.0).powf(0.45) * (1.0 - up).max(0.0).powf(0.80) / 0.525;
    let rib = (angle / TAU * RIBS).rem_euclid(1.0) - 0.5; // 0 on a rib, half between two
    let fold = 1.0 - (2.0 * rib.abs()).powi(2);
    let mut girth = body * (0.84 + 0.16 * fold.sqrt());
    let ripe = GREEN.lerp(YELLOW, ease(0.10, 0.36, up));
    let mut color = ripe.lerp(ORANGE, ease(0.62, 0.92, up + 0.10 * (1.0 - fold)));

    // One side is open: pale flesh, and a row of seeds.
    let (low, high) = (0.17, 0.90);
    let along = (up - low) / (high - low);
    let side = angle.rem_euclid(TAU) - PI; // the opening faces the other way
    if (0.0..=1.0).contains(&along) {
        let half = 0.62 * (PI * along).sin().max(0.0).powf(0.7);
        let inside = ease(half, half - 0.10, side.abs());
        let row = (along * SEEDS).fract() - 0.5;
        let wide = 0.62 * half;
        let far = (side / wide.max(0.01)).powi(2) + (row / 0.40).powi(2);
        let seed = ease(1.0, 0.72, far);
        girth *= 1.0 - inside * (0.17 - 0.17 * (1.0 - far).max(0.0).sqrt());
        color = color.lerp(CREAM, inside).lerp(SEED, inside * seed);
    }
    (girth, color)
}

#[derive(Default)]
struct Shape {
    positions: Vec<Vec3>,
    normals: Vec<Vec3>,
    colors: Vec<Vec3>,
    indices: Vec<u32>,
}

impl Shape {
    /// A sheet of points, row by row.
    fn sheet(&mut self, rows: usize, columns: usize, point: impl Fn(f32, f32) -> (Vec3, Vec3)) {
        let first = self.positions.len() as u32;
        for row in 0..=rows {
            for column in 0..=columns {
                let (r, c) = (row as f32 / rows as f32, column as f32 / columns as f32);
                let (position, color) = point(r, c);
                // Which way it faces, from its closest neighbors; the tips have no width.
                let (level, step) = (r.clamp(0.02, 0.98), 0.004);
                let across = point(level, c + step).0 - point(level, c - step).0;
                let along = point(level + step, c).0 - point(level - step, c).0;
                self.positions.push(position);
                self.normals.push(across.cross(along).normalize_or(Vec3::Z));
                self.colors.push(color);
                if row < rows && column < columns {
                    let near = first + (row * (columns + 1) + column) as u32;
                    let far = near + columns as u32 + 1;
                    self.indices.extend([near, near + 1, far, near + 1, far + 1, far]);
                }
            }
        }
    }
}

/// Around the origin, z up like everything in the simulator.
pub fn mesh() -> Mesh {
    let mut shape = Shape::default();
    shape.sheet(UP, ROUND, |up, around| {
        let angle = TAU * around;
        let (girth, color) = skin(up, angle);
        let (sin, cos) = angle.sin_cos();
        let out = 0.80 * RADIUS * girth;
        (Vec3::new(out * cos, out * sin, RADIUS * (2.0 * up - 1.0)), color)
    });
    // Leaves around its foot: they rise along it, then fall away.
    for leaf in 0..5 {
        let turn = Quat::from_rotation_z(TAU * (leaf as f32 + 0.5) / 5.0);
        for face in [1.0, -1.0] {
            shape.sheet(10, 4, |along, across| {
                let side = (2.0 * across - 1.0) * face;
                let wide = 0.030 * (PI * along.powf(0.75)).sin().max(0.0);
                let out = 0.020 + 0.100 * along;
                let rise = 0.052 * (PI * 0.80 * along).sin() - 0.012 * side.abs() * (1.0 - along);
                let point = Vec3::new(out, wide * side, rise - RADIUS + 0.004 - 0.0004 * face);
                let vein = 1.0 + 0.9 * ease(0.25, 0.0, side.abs());
                (turn * point, LEAF * vein * (0.8 + 0.6 * along))
            });
        }
    }
    let colors: Vec<_> = shape.colors.iter().map(|c| c.extend(1.0).to_array()).collect();
    Mesh::new(PrimitiveTopology::TriangleList, RenderAssetUsages::RENDER_WORLD)
        .with_inserted_attribute(Mesh::ATTRIBUTE_POSITION, shape.positions)
        .with_inserted_attribute(Mesh::ATTRIBUTE_NORMAL, shape.normals)
        .with_inserted_attribute(Mesh::ATTRIBUTE_COLOR, colors)
        .with_inserted_indices(Indices::U32(shape.indices))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_fruit_is_as_large_as_what_creatures_eat() {
        let mesh = mesh();
        let points = mesh.attribute(Mesh::ATTRIBUTE_POSITION).unwrap().as_float3().unwrap();
        let body = &points[..(UP + 1) * (ROUND + 1)];
        let far = body.iter().map(|p| Vec3::from(*p).length()).fold(0.0, f32::max);
        let high = body.iter().map(|p| p[2]).fold(f32::MIN, f32::max);
        assert!((far - RADIUS).abs() < 0.004 && (high - RADIUS).abs() < 1e-6, "{far} {high}");
        assert!(points.iter().all(|p| p[2] >= -RADIUS - 0.012));
        // It faces outward.
        let normals = mesh.attribute(Mesh::ATTRIBUTE_NORMAL).unwrap().as_float3().unwrap();
        let out = |i: &usize| Vec3::from(normals[*i]).dot(Vec3::from(body[*i])) > 0.0;
        assert!((0..body.len()).filter(out).count() > body.len() * 9 / 10);
    }
}
