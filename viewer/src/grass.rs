//! A lawn around the camera, wherever it goes.
//!
//! One square meter is sown a few times, more or less densely, and drawn again and again. The
//! shader puts each blade on the ground, moves it with the wind and lets feet push it aside.

use bevy::{
    asset::RenderAssetUsages,
    camera::primitives::Aabb,
    light::NotShadowCaster,
    mesh::{Indices, PrimitiveTopology},
    prelude::*,
};

use crate::{
    paint::{FEET, Paint},
    scene::{CurrentReplay, Shown, View, stage_rotation},
};

// The same numbers as in `look.wesl`.
const NEAR: f32 = 0.9;
const FALL: f32 = 1.3;
const FAR: f32 = 14.0;
const THICK: usize = 6000; // blades in a square meter

/// Up a blade, how wide it is, from the closest to the camera to the furthest.
const SHAPES: [&[(f32, f32)]; 3] = [
    &[(0.0, 0.80), (0.34, 1.0), (0.70, 0.70), (1.0, 0.0)],
    &[(0.0, 0.85), (0.52, 1.0), (1.0, 0.0)],
    &[(0.0, 1.12), (1.0, 0.0)],
];
/// From how far each lawn is used, and the shape of its blades.
const LAWNS: [(f32, usize); 5] = [(0.0, 0), (1.5, 1), (3.0, 2), (5.5, 2), (9.0, 2)];

pub type Lawns = [Handle<Mesh>; LAWNS.len()];

/// One square meter, by its place from the one under the camera.
#[derive(Component)]
pub struct Sod(IVec2);

/// The grass of the replay on stage, which feet push aside.
#[derive(Resource)]
pub struct Lawn(Handle<Paint>);

/// Numbers between 0 and 1 that look random, the same at every start.
fn random(seed: usize) -> f32 {
    let mut x = (seed as u32).wrapping_mul(0x9e37_79b9) ^ 0x6d2b_79f5;
    x = (x ^ (x >> 15)).wrapping_mul(0x2c1b_3c6d);
    x = (x ^ (x >> 12)).wrapping_mul(0x297a_2d39);
    (x ^ (x >> 15)) as f32 / u32::MAX as f32
}

/// The first blades of a square meter. However many there are, they cover it evenly.
fn sow(count: usize, shape: &[(f32, f32)]) -> Mesh {
    let (mut positions, mut uvs, mut colors) = (Vec::new(), Vec::new(), Vec::new());
    let mut indices = Vec::new();
    for i in 0..count {
        let loose = 0.42 / (i as f32 + 1.0).sqrt();
        let place = |step: f64, k: usize| {
            let even = (0.5 + i as f64 * step).fract() as f32;
            (even + (random(6 * i + k) - 0.5) * loose).rem_euclid(1.0) - 0.5
        };
        // The even sequence R2 of Martin Roberts, "The Unreasonable Effectiveness of
        // Quasirandom Sequences", 2018.
        let (x, z) = (place(0.754_877_666_2, 0), place(0.569_840_291_0, 1));
        let rank = (i as f32 + 0.5) / THICK as f32;
        let own = [2, 3, 4, 5].map(|k| random(6 * i + k));
        for (level, &(up, wide)) in shape.iter().enumerate() {
            let next = positions.len() as u32;
            let tip = level + 1 == shape.len();
            for side in if tip { &[0.0][..] } else { &[-1.0, 1.0] } {
                positions.push([x, rank, z]);
                uvs.push([up, side * wide]);
                colors.push(own);
            }
            if tip {
                indices.extend([next - 2, next - 1, next]);
            } else if level > 0 {
                indices.extend([next - 2, next - 1, next, next, next - 1, next + 1]);
            }
        }
    }
    Mesh::new(PrimitiveTopology::TriangleList, RenderAssetUsages::RENDER_WORLD)
        .with_inserted_attribute(Mesh::ATTRIBUTE_POSITION, positions)
        .with_inserted_attribute(Mesh::ATTRIBUTE_UV_0, uvs)
        .with_inserted_attribute(Mesh::ATTRIBUTE_COLOR, colors)
        .with_inserted_indices(Indices::U32(indices))
}

/// How many blades of a square meter are left at a distance.
fn left(distance: f32) -> usize {
    (THICK as f32 * (NEAR / distance.max(NEAR)).powf(FALL)).ceil() as usize
}

/// A lawn for each distance. Slow enough to be done only once.
pub fn sow_all(meshes: &mut Assets<Mesh>) -> Lawns {
    LAWNS.map(|(from, shape)| meshes.add(sow(left(from), SHAPES[shape])))
}

pub fn spawn(
    commands: &mut Commands,
    lawns: &Lawns,
    grass: Handle<Paint>,
    owner: impl Bundle + Clone,
) {
    let far = FAR.ceil() as i32;
    for (x, z) in (-far..=far).flat_map(|x| (-far..=far).map(move |z| (x, z))) {
        let cell = IVec2::new(x, z);
        // The camera may be anywhere in its square meter, and a blade anywhere in its own.
        let closest = cell.as_vec2().length() - 2.0_f32.sqrt();
        if closest > FAR {
            continue;
        }
        let lawn = LAWNS.iter().rposition(|(from, _)| closest.max(0.0) >= *from).unwrap_or(0);
        commands.spawn((
            Sod(cell),
            owner.clone(),
            Mesh3d(lawns[lawn].clone()),
            MeshMaterial3d(grass.clone()),
            Transform::default(),
            NotShadowCaster,
            // The shader moves the blades to the ground, which can be a few meters away.
            Aabb { center: Vec3A::ZERO, half_extents: Vec3A::new(0.6, 6.0, 0.6) },
        ));
    }
    commands.insert_resource(Lawn(grass));
}

/// Moves the lawn by whole meters, so that no blade is seen to move.
pub fn follow(
    view: Single<(&View, &Transform)>,
    mut sods: Query<(&Sod, &mut Transform), Without<View>>,
) {
    let under = view.1.translation.xz().floor();
    for (sod, mut transform) in &mut sods {
        let place = under + sod.0.as_vec2() + 0.5;
        transform.set_if_neq(Transform::from_xyz(place.x, 0.0, place.y));
    }
}

/// Tells the grass where the blocks are.
pub fn part(
    replay: Res<CurrentReplay>,
    shown: Res<Shown>,
    lawn: Option<Res<Lawn>>,
    mut paints: ResMut<Assets<Paint>>,
) {
    let Some(mut grass) = lawn.and_then(|lawn| paints.get_mut(&lawn.0)) else { return };
    let (header, turn) = (&replay.0.header, stage_rotation());
    let mut feet = [Vec4::ZERO; FEET];
    let blocks = header.genome.blocks.iter().zip(&shown.0.blocks);
    for (foot, (block, (position, rotation))) in feet.as_chunks_mut::<2>().0.iter_mut().zip(blocks)
    {
        let [long, wide, high] = block.size;
        let along = |x: f32| turn * (*position + *rotation * (Vec3::X * x));
        // How far the block goes below its middle line, and beside it.
        let (side, up) = (*rotation * Vec3::Y, *rotation * Vec3::Z);
        let below = (side.z.abs() * wide + up.z.abs() * high) / 2.0;
        let across = |axis: Vec3, size: f32| axis.truncate().length() * size;
        let radius = across(side, wide).max(across(up, high)) / 2.0;
        foot[0] = along(header.gap).extend(radius);
        foot[1] = along(header.gap + long).extend(below);
    }
    let center = turn * shown.0.center;
    let reach = feet.iter().map(|f| f.truncate().distance(center)).fold(0.0, f32::max);
    grass.look.tint = center.extend(reach.min(20.0) + 0.3);
    grass.look.feet = feet;
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn blades_get_fewer_with_distance_and_cover_the_ground_evenly() {
        assert_eq!(left(0.0), THICK);
        assert!(left(3.0) < THICK / 3 && left(FAR) > 100);
        let mesh = sow(400, SHAPES[2]);
        let places = mesh.attribute(Mesh::ATTRIBUTE_POSITION).unwrap().as_float3().unwrap();
        for quarter in [(-1.0, -1.0), (-1.0, 1.0), (1.0, -1.0), (1.0, 1.0)] {
            let inside = places.iter().filter(|p| p[0] * quarter.0 > 0.0 && p[2] * quarter.1 > 0.0);
            assert!((inside.count() as f32 / 3.0 - 100.0).abs() < 10.0);
        }
    }

    #[test]
    fn heights_of_the_lawn_and_of_the_shader_agree() {
        let look = include_str!("look.wesl");
        for (name, value) in [("NEAR", NEAR), ("FALL", FALL), ("FAR", FAR)] {
            let line = format!("const {name} = {value:?};");
            assert!(look.contains(&line), "{line}");
        }
    }
}
