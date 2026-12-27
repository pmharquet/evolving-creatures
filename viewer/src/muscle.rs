//! Draws a muscle in one piece: a red belly that thins out into a pale tendon at each end.
//!
//! In the simulation a muscle is a cable through four points. The drawing rounds it into a curve
//! that keeps both ends and the middle of the crossing, where the muscle passes its joint.

use std::f32::consts::TAU;

use bevy::{
    asset::RenderAssetUsages, mesh::Indices, prelude::*, render::render_resource::PrimitiveTopology,
};

const TENDON: LinearRgba = LinearRgba::rgb(0.66, 0.66, 0.62);
const AT_REST: LinearRgba = LinearRgba::rgb(0.25, 0.018, 0.018);
const AT_WORK: LinearRgba = LinearRgba::rgb(0.92, 0.036, 0.018);
const HALF: usize = 36; // rings on each side of the joint
const RINGS: usize = 2 * HALF + 1;
const SIDES: usize = 18;

/// What stays the same while a muscle works.
#[derive(Debug, Clone)]
pub struct Build {
    /// Of the belly, at its thickest and at its usual length.
    radius: f32,
    /// Length of each tendon: only the belly gets shorter.
    tendon: f32,
    /// The usual length of the belly.
    rest: f32,
}

impl Build {
    /// From the ways the muscle goes during the recording.
    pub fn new(radius: f32, ways: impl Iterator<Item = [Vec3; 4]>) -> Self {
        let lengths: Vec<f32> = ways.map(|way| length(&curve(way))).collect();
        let shortest = lengths.iter().copied().fold(f32::INFINITY, f32::min);
        let mean = lengths.iter().sum::<f32>() / lengths.len() as f32;
        let tendon = 0.08 * shortest;
        Self { radius, tendon, rest: mean - 2.0 * tendon }
    }
}

struct Ring {
    center: Vec3,
    way: Vec3,
    /// Distance from the start, along the muscle.
    along: f32,
}

pub fn color(activation: f32) -> Color {
    AT_REST.mix(&AT_WORK, activation.clamp(0.0, 1.0)).into()
}

/// Two arcs that meet halfway through the crossing, heading the same way.
fn curve([start, before, after, end]: [Vec3; 4]) -> Vec<Ring> {
    let middle = before.midpoint(after);
    let mut rings: Vec<Ring> = Vec::with_capacity(RINGS);
    for i in 0..RINGS {
        // Rings are closer together at the tips, which are round, and at the joint, which bends.
        let close = |step: usize| {
            let share = step as f32 / HALF as f32;
            share * share * (3.0 - 2.0 * share)
        };
        let (arc, t) = if i <= HALF {
            ([start, before, middle], close(i))
        } else {
            ([middle, after, end], close(i - HALF))
        };
        let (first, second) = (arc[0].lerp(arc[1], t), arc[1].lerp(arc[2], t));
        let center = first.lerp(second, t);
        let last = rings.last();
        rings.push(Ring {
            center,
            way: (second - first).normalize_or(last.map_or(Vec3::X, |r| r.way)),
            along: last.map_or(0.0, |r| r.along + r.center.distance(center)),
        });
    }
    rings
}

fn length(rings: &[Ring]) -> f32 {
    rings[RINGS - 1].along
}

/// How thick the belly is at each ring, from 0 (tendon) to 1. It is thickest beside the longer
/// bone, away from the joint.
fn fullness(rings: &[Ring], tendon: f32) -> Vec<f32> {
    let (length, joint) = (length(rings), rings[HALF].along);
    let thickest = if joint > length / 2.0 { joint / 2.0 } else { (joint + length) / 2.0 };
    let belly = length - 2.0 * tendon;
    let peak = ((thickest - tendon) / belly).clamp(0.36, 0.64);
    let share = |ring: &Ring| ((ring.along - tendon) / belly).clamp(0.0, 1.0);
    let rise = |x: f32| (x / peak).powf(2.6 * peak);
    let fall = |x: f32| ((1.0 - x) / (1.0 - peak)).powf(2.6 * (1.0 - peak));
    rings.iter().map(share).map(|x| rise(x) * fall(x)).collect()
}

/// A tube without a shape yet.
pub fn mesh() -> Mesh {
    let mut indices = Vec::new();
    for ring in 0..RINGS - 1 {
        for side in 0..SIDES {
            let (near, far) = (ring * (SIDES + 1) + side, (ring + 1) * (SIDES + 1) + side);
            indices.extend([near, near + 1, far, near + 1, far + 1, far].map(|i| i as u32));
        }
    }
    let nothing = vec![[0.0_f32; 3]; RINGS * (SIDES + 1)];
    Mesh::new(PrimitiveTopology::TriangleList, RenderAssetUsages::default())
        .with_inserted_attribute(Mesh::ATTRIBUTE_POSITION, nothing.clone())
        .with_inserted_attribute(Mesh::ATTRIBUTE_NORMAL, nothing)
        .with_inserted_indices(Indices::U32(indices))
}

/// Gives the tube the shape and the color of a muscle at work.
pub fn show(mesh: &mut Mesh, build: &Build, way: [Vec3; 4], effort: f32) {
    let rings = curve(way);
    let (length, fullness) = (length(&rings), fullness(&rings, build.tendon));
    // Flesh keeps its volume: a belly that gets shorter gets thicker.
    let swollen = (build.rest / (length - 2.0 * build.tendon)).sqrt() * (1.0 + 0.15 * effort);
    let tendon = 0.34 * build.radius;
    let radii: Vec<f32> = (rings.iter().zip(&fullness))
        .map(|(ring, full)| {
            let tip = (1.0 - ring.along.min(length - ring.along) / tendon).max(0.0);
            (tendon + (build.radius * swollen - tendon) * full) * (1.0 - tip * tip).sqrt()
        })
        .collect();

    let red = color(effort).to_linear();
    let (mut positions, mut normals, mut colors) = (Vec::new(), Vec::new(), Vec::new());
    let mut across = rings[0].way.any_orthonormal_vector();
    for (i, ring) in rings.iter().enumerate() {
        let (before, after) = (i.saturating_sub(1), (i + 1).min(RINGS - 1));
        across = Quat::from_rotation_arc(rings[before].way, ring.way) * across;
        let other = ring.way.cross(across);
        let run = (rings[after].along - rings[before].along).max(1e-6);
        let slope = (radii[after] - radii[before]) / run;
        let paint = TENDON.mix(&red, (fullness[i] / 0.25).min(1.0).powi(2)).to_f32_array();
        for side in 0..=SIDES {
            let (sin, cos) = (TAU * side as f32 / SIDES as f32).sin_cos();
            let out = across * cos + other * sin;
            positions.push((ring.center + radii[i] * out).to_array());
            normals.push((out - slope * ring.way).normalize().to_array());
            colors.push(paint);
        }
    }
    mesh.insert_attribute(Mesh::ATTRIBUTE_POSITION, positions);
    mesh.insert_attribute(Mesh::ATTRIBUTE_NORMAL, normals);
    mesh.insert_attribute(Mesh::ATTRIBUTE_COLOR, colors);
}

/// Where a drawn muscle starts, passes its joint and ends.
pub fn landmarks(mesh: &Mesh) -> [Vec3; 3] {
    let positions = mesh.attribute(Mesh::ATTRIBUTE_POSITION).and_then(|a| a.as_float3()).unwrap();
    [0, HALF, RINGS - 1].map(|ring| {
        let first = ring * (SIDES + 1);
        Vec3::from(positions[first]).midpoint(Vec3::from(positions[first + SIDES / 2]))
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Along a bone, beside a joint folded at a right angle, then along the next bone.
    const FOLDED: [Vec3; 4] = [
        Vec3::new(0.0, 0.0, 0.01),
        Vec3::new(0.2, 0.0, 0.02),
        Vec3::new(0.22, 0.0, 0.0),
        Vec3::new(0.21, 0.0, -0.1),
    ];

    /// Thickness and redness of each ring.
    fn drawn(build: &Build, way: [Vec3; 4], effort: f32) -> Vec<(f32, bool)> {
        let mut mesh = mesh();
        show(&mut mesh, build, way, effort);
        let positions = mesh.attribute(Mesh::ATTRIBUTE_POSITION).unwrap().as_float3().unwrap();
        let Some(bevy::mesh::VertexAttributeValues::Float32x4(colors)) =
            mesh.attribute(Mesh::ATTRIBUTE_COLOR)
        else {
            panic!("no colors");
        };
        (0..RINGS)
            .map(|ring| {
                let i = ring * (SIDES + 1);
                let across =
                    Vec3::from(positions[i]).distance(Vec3::from(positions[i + SIDES / 2]));
                (across / 2.0, colors[i][0] > 2.0 * colors[i][1])
            })
            .collect()
    }

    #[test]
    fn a_muscle_bends_without_a_kink() {
        let rings = curve(FOLDED);
        for pair in rings.windows(2) {
            assert!(pair[0].way.angle_between(pair[1].way) < 0.25);
        }
        for point in FOLDED {
            let nearest = rings.iter().map(|r| r.center.distance(point)).fold(1.0, f32::min);
            assert!(nearest < 0.008, "{point} is {nearest} m away");
        }
    }

    #[test]
    fn it_is_drawn_from_end_to_end() {
        let mut mesh = mesh();
        show(&mut mesh, &Build::new(0.01, [FOLDED].into_iter()), FOLDED, 0.5);
        let expected = [FOLDED[0], FOLDED[1].midpoint(FOLDED[2]), FOLDED[3]];
        for (drawn, expected) in landmarks(&mesh).into_iter().zip(expected) {
            assert!(drawn.distance(expected) < 1e-6);
        }
    }

    #[test]
    fn the_belly_shortens_and_thickens_but_tendons_do_not_change() {
        let long = [0.0, 0.16, 0.2, 0.3].map(|x| Vec3::X * x);
        let short = [0.0, 0.16, 0.17, 0.24].map(|x| Vec3::X * x);
        let build = Build::new(0.01, [long, short].into_iter());
        let belly = |way| {
            let (rings, drawn) = (curve(way), drawn(&build, way, 0.0));
            let red: Vec<_> = (0..RINGS).filter(|i| drawn[*i].1).collect();
            let (first, last) = (red[0], red[red.len() - 1]);
            let thickest = drawn.iter().map(|d| d.0).fold(0.0, f32::max);
            (rings[last].along - rings[first].along, thickest)
        };
        let ((stretched, thin), (pulled, thick)) = (belly(long), belly(short));
        assert!(pulled < 0.85 * stretched && thick > 1.05 * thin);
        let volume = |length: f32, radius: f32| length * radius * radius;
        assert!((volume(stretched, thin) / volume(pulled, thick) - 1.0).abs() < 0.1);
    }

    #[test]
    fn both_ends_are_pale_and_thin() {
        let drawn = drawn(&Build::new(0.01, [FOLDED].into_iter()), FOLDED, 1.0);
        let along = |ring: Option<usize>| curve(FOLDED)[ring.unwrap()].along;
        let red = along(drawn.iter().rposition(|d| d.1)) - along(drawn.iter().position(|d| d.1));
        assert!(!drawn[0].1 && !drawn[RINGS - 1].1);
        assert!(red > 0.6 * length(&curve(FOLDED)), "{red}");
        assert!(drawn[0].0 < 1e-4 && drawn[RINGS - 1].0 < 1e-4);
    }

    #[test]
    fn muscles_redden_with_effort() {
        let (rest, work) = (color(0.0).to_linear(), color(1.0).to_linear());
        assert!(work.red > 3.0 * rest.red && work.blue <= rest.blue);
    }
}
