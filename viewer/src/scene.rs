//! What is on stage: a lawn in the sun, and a see-through creature.
//!
//! The creature follows the 2013 videos of muscle-driven bipeds: pale translucent blocks around
//! blue bones, and red muscles that hug these bones, shorten and swell.

use std::f32::consts::{FRAC_PI_2, PI};

use bevy::{
    camera::visibility::NoFrustumCulling,
    core_pipeline::tonemapping::{DebandDither, Tonemapping},
    input::mouse::{AccumulatedMouseMotion, AccumulatedMouseScroll, MouseScrollUnit},
    light::{CascadeShadowConfigBuilder, DirectionalLightShadowMap, NotShadowCaster},
    mesh::VertexAttributeValues,
    prelude::*,
};

use crate::{
    course::Piece,
    grass,
    muscle::{self, Build},
    paint::{self, Kind, Paint},
    playback::Playback,
    replay::{Eye, Pose, RAYS, Replay, Seen, Spot},
};

const BONE: LinearRgba = LinearRgba::rgb(0.020, 0.088, 0.390);
const WHITE: LinearRgba = LinearRgba::rgb(0.90, 0.91, 0.89);
const ON_GROUND: Color = Color::srgba(0.95, 0.60, 0.10, 0.55);
const ON_WATER: Color = Color::srgba(0.05, 0.45, 0.95, 0.75);
const ON_FOOD: Color = Color::srgba(0.30, 0.62, 0.05, 0.9);
const SIGHT: f32 = 5.0; // m; rays that go further see nothing
const GROUND_SIZE: f32 = 2000.0;

#[derive(Resource)]
pub struct CurrentReplay(pub Replay);

/// The pose on screen, possibly between two recorded frames.
#[derive(Resource)]
pub struct Shown(pub Pose);

/// Leaves the stage with the replay it belongs to.
#[derive(Component, Clone)]
pub struct OfReplay;

/// Marks shown on demand.
#[derive(Resource, Default)]
pub struct Marks {
    pub center: bool,
    pub sight: bool,
}

/// Parent of everything recorded. It turns the simulator's axes (z up) into Bevy's (y up), so
/// that its children keep the recorded numbers unchanged.
#[derive(Component)]
pub struct Stage;

/// What moves or changes during playback. Everything else hangs from a block.
#[derive(Component)]
pub enum Part {
    Block(usize),
    /// In the order of the genome, with the four points it goes through.
    Muscle {
        index: usize,
        stops: [Spot; 4],
        build: Build,
    },
    Center,
    /// Mark on the ground right below the center of mass.
    Plumb,
    /// One ray of an eye, in the order of the recording.
    Ray {
        index: usize,
        eye: Spot,
        direction: Vec3,
    },
}

pub fn stage_rotation() -> Quat {
    Quat::from_rotation_x(-FRAC_PI_2)
}

/// Stretches a rod one meter long and one meter wide between two points.
pub fn between(start: Vec3, end: Vec3, radius: f32) -> Transform {
    let line = end - start;
    Transform {
        translation: start.midpoint(end),
        rotation: Quat::from_rotation_arc(Vec3::Y, line.normalize_or(Vec3::Y)),
        scale: Vec3::new(radius, line.length(), radius),
    }
}

/// Makes a bone long enough to hold the muscles attached along it.
fn reach([from, to]: [f32; 2], held: impl Iterator<Item = f32>, radius: f32) -> (f32, f32) {
    // Its round tips hold what lies a little further.
    let spare = 0.7 * radius;
    held.fold((from, to), |(from, to), x| (from.min(x + spare), to.max(x - spare)))
}

/// Meshes and materials that many parts share.
pub struct Look {
    cube: Handle<Mesh>,
    pub rod: Handle<Mesh>,
    bone: Handle<Mesh>,
    ball: Handle<Mesh>,
    flesh: Handle<Paint>,
    blue: Handle<Paint>,
    muscle: Handle<Paint>,
    eye: Handle<Paint>,
}

impl Look {
    fn new(meshes: &mut Assets<Mesh>, paints: &mut Assets<Paint>) -> Self {
        Self {
            cube: meshes.add(Cuboid::new(1.0, 1.0, 1.0)),
            rod: meshes.add(Cylinder::new(1.0, 1.0)),
            bone: meshes.add(shaft()),
            ball: meshes.add(Sphere::new(1.0).mesh().uv(32, 18)),
            flesh: paints.add(Paint::new(Kind::Glass)),
            blue: paints.add(Paint::solid(BONE, 0.4)),
            muscle: paints.add(Paint::solid(LinearRgba::WHITE, 0.6)), // the mesh holds the colors
            eye: paints.add(Paint::eye(WHITE)),
        }
    }
}

/// A rod one meter long and one meter wide, a little thinner in its middle.
fn shaft() -> Mesh {
    let mut mesh = Cylinder::new(1.0, 1.0).mesh().segments(12).without_caps().build();
    if let Some(VertexAttributeValues::Float32x3(positions)) =
        mesh.attribute_mut(Mesh::ATTRIBUTE_POSITION)
    {
        for [x, y, z] in positions {
            let waist = 1.0 - 0.16 * (PI * (*y + 0.5)).sin();
            (*x, *z) = (*x * waist, *z * waist);
        }
    }
    mesh
}

pub fn clear(mut commands: Commands, old: Query<Entity, With<OfReplay>>) {
    for entity in &old {
        commands.entity(entity).despawn();
    }
}

pub fn spawn_creature(
    mut commands: Commands,
    replay: Res<CurrentReplay>,
    mut meshes: ResMut<Assets<Mesh>>,
    mut materials: ResMut<Assets<StandardMaterial>>,
    mut paints: ResMut<Assets<Paint>>,
) {
    let header = &replay.0.header;
    let look = Look::new(&mut meshes, &mut paints);
    let turn = Transform::from_rotation(stage_rotation());
    let stage = commands.spawn((Stage, OfReplay, turn, Visibility::default())).id();

    let mut blocks = Vec::new();
    for (i, block) in header.genome.blocks.iter().enumerate() {
        let size = Vec3::from(block.size);
        let middle = Vec3::X * (header.gap + size.x / 2.0);
        let entity = commands
            .spawn((Part::Block(i), Transform::default(), Visibility::default(), ChildOf(stage)))
            // Bones and muscles cast shadows; flesh lets light through.
            .with_child((
                Mesh3d(look.cube.clone()),
                MeshMaterial3d(look.flesh.clone()),
                Transform::from_translation(middle).with_scale(size),
                NotShadowCaster,
            ))
            .id();
        blocks.push(entity);
    }
    let thickness = |spot: &Spot| {
        let [_, width, height] = header.genome.blocks[spot.block].size;
        width.min(height)
    };

    for (i, [start, end]) in header.bones.iter().enumerate() {
        let radius = (0.09 * thickness(start) + 0.004).clamp(0.005, 0.014);
        let (mut from, mut to) = (Vec3::from(start.position), Vec3::from(end.position));
        // The first bone of a block goes along it; the others lead to joints.
        if i == 0 || header.bones[i - 1][0].block != start.block {
            let tips = header.muscles.iter().flat_map(|stops| [&stops[0], &stops[3]]);
            let held = tips.filter(|tip| tip.block == start.block).map(|tip| tip.position[0]);
            (from.x, to.x) = reach([from.x, to.x], held, radius);
        }
        commands.entity(blocks[start.block]).with_children(|parent| {
            parent.spawn((
                Mesh3d(look.bone.clone()),
                MeshMaterial3d(look.blue.clone()),
                between(from, to, radius),
            ));
            for tip in [from, to] {
                parent.spawn((
                    Mesh3d(look.ball.clone()),
                    MeshMaterial3d(look.blue.clone()),
                    Transform::from_translation(tip).with_scale(Vec3::splat(1.22 * radius)),
                ));
            }
        });
    }

    for (index, stops) in header.muscles.iter().enumerate() {
        // As thick as its force asks for, but no more than what its blocks can hold.
        let room = thickness(&stops[0]).min(thickness(&stops[3]));
        let radius = (0.0006 * header.genome.muscles[index].force.sqrt())
            .clamp(0.0045, 0.015)
            .min(0.17 * room);
        let ways = replay.0.frames().iter().step_by(10).map(|pose| place_all(stops, pose));
        commands.spawn((
            Part::Muscle { index, stops: *stops, build: Build::new(radius, ways) },
            Mesh3d(meshes.add(muscle::mesh())),
            MeshMaterial3d(look.muscle.clone()),
            Transform::default(),
            NoFrustumCulling, // its shape changes, and so would its bounds
            ChildOf(stage),
        ));
    }

    for (index, eye) in header.eyes.iter().enumerate() {
        let radius = (0.16 * thickness(&eye.spot)).clamp(0.010, 0.022);
        spawn_eye(&mut commands, &look, blocks[eye.spot.block], eye, radius);
        for (i, direction) in eye.rays.iter().enumerate() {
            commands.spawn((
                Part::Ray {
                    index: index * RAYS + i,
                    eye: eye.spot,
                    direction: Vec3::from(*direction),
                },
                Mesh3d(look.rod.clone()),
                MeshMaterial3d(materials.add(StandardMaterial {
                    base_color: ON_GROUND,
                    alpha_mode: AlphaMode::Blend,
                    unlit: true,
                    ..default()
                })),
                Transform::default(),
                Visibility::Hidden,
                NotShadowCaster,
                ChildOf(stage),
            ));
        }
    }

    // Pulled about a tenth closer to the eye, so that neither flesh nor grass hides it.
    let mark = materials.add(StandardMaterial {
        base_color: Color::srgb(0.10, 0.10, 0.12),
        unlit: true,
        depth_bias: 1_000_000.0,
        ..default()
    });
    commands.spawn((
        Part::Center,
        Mesh3d(look.ball),
        MeshMaterial3d(mark.clone()),
        Transform::from_scale(Vec3::splat(0.010)),
        Visibility::Hidden,
        NotShadowCaster,
        ChildOf(stage),
    ));
    commands.spawn((
        Part::Plumb,
        Mesh3d(meshes.add(Annulus::new(0.022, 0.030))),
        MeshMaterial3d(mark),
        Transform::default(),
        Visibility::Hidden,
        NotShadowCaster,
        ChildOf(stage),
    ));
}

/// Sunk in the flesh, so that only its front comes out of the block.
fn spawn_eye(commands: &mut Commands, look: &Look, block: Entity, eye: &Eye, radius: f32) {
    let outward = Vec3::from(eye.outward);
    commands.spawn((
        Mesh3d(look.ball.clone()),
        MeshMaterial3d(look.eye.clone()),
        Transform::from_translation(Vec3::from(eye.spot.position) - 0.45 * radius * outward)
            .with_rotation(Quat::from_rotation_arc(Vec3::Z, outward))
            .with_scale(Vec3::splat(radius)),
        ChildOf(block),
    ));
}

fn place(spot: &Spot, pose: &Pose) -> Vec3 {
    let (position, rotation) = pose.blocks[spot.block];
    position + rotation * Vec3::from(spot.position)
}

fn place_all(spots: &[Spot; 4], pose: &Pose) -> [Vec3; 4] {
    spots.each_ref().map(|spot| place(spot, pose))
}

/// What gives a muscle its shape and a ray its color.
type Painted<'a> = (Option<&'a Mesh3d>, Option<&'a MeshMaterial3d<StandardMaterial>>);

pub fn show_pose(
    replay: Res<CurrentReplay>,
    playback: Res<Playback>,
    mut shown: ResMut<Shown>,
    mut parts: Query<(&Part, &mut Transform, Painted)>,
    mut meshes: ResMut<Assets<Mesh>>,
    mut materials: ResMut<Assets<StandardMaterial>>,
) {
    shown.0 = replay.0.pose(playback.position);
    let pose = &shown.0;
    for (part, mut transform, (mesh, material)) in &mut parts {
        match part {
            Part::Block(i) => (transform.translation, transform.rotation) = pose.blocks[*i],
            Part::Muscle { index, stops, build } => {
                if let Some(mut mesh) = mesh.and_then(|mesh| meshes.get_mut(&mesh.0)) {
                    let effort = pose.activations[*index];
                    muscle::show(&mut mesh, build, place_all(stops, pose), effort);
                }
            }
            Part::Center => transform.translation = pose.center,
            Part::Plumb => {
                let ground = replay.0.course.as_ref();
                let height = ground.map_or(0.0, |c| c.height(pose.center.x, pose.center.y));
                transform.translation = pose.center.with_z(height + 0.003);
            }
            Part::Ray { index, eye, direction } => {
                let (distance, seen) = pose.sights[*index];
                let direction = pose.blocks[eye.block].1 * *direction;
                // Rays that meet nothing are not drawn: they would hide the others.
                let radius = if distance < SIGHT { 0.0014 } else { 0.0 };
                let start = place(eye, pose);
                *transform = between(start, start + direction * distance, radius);
                if let Some(mut m) = material.and_then(|m| materials.get_mut(&m.0)) {
                    m.base_color = match seen {
                        Seen::Ground => ON_GROUND,
                        Seen::Water => ON_WATER,
                        Seen::Food => ON_FOOD,
                    };
                }
            }
        }
    }
}

/// Food disappears as it is eaten, and comes back when the replay starts again.
pub fn show_food(
    replay: Res<CurrentReplay>,
    playback: Res<Playback>,
    mut pieces: Query<(&Piece, &mut Visibility)>,
) {
    let frame = playback.position as usize;
    for (piece, mut visibility) in &mut pieces {
        let left = replay.0.food()[piece.0].is_left(frame);
        visibility.set_if_neq(if left { Visibility::Inherited } else { Visibility::Hidden });
    }
}

pub fn show_marks(marks: Res<Marks>, mut parts: Query<(&Part, &mut Visibility)>) {
    for (part, mut visibility) in &mut parts {
        let asked = match part {
            Part::Center | Part::Plumb => marks.center,
            Part::Ray { .. } => marks.sight,
            _ => continue,
        };
        visibility.set_if_neq(if asked { Visibility::Inherited } else { Visibility::Hidden });
    }
}

pub fn spawn_ground(
    mut commands: Commands,
    replay: Res<CurrentReplay>,
    mut meshes: ResMut<Assets<Mesh>>,
    mut paints: ResMut<Assets<Paint>>,
    mut images: ResMut<Assets<Image>>,
    mut lawns: Local<Option<grass::Lawns>>,
) {
    let course = replay.0.course.as_ref();
    let map = images.add(paint::map(course));
    let lawns = lawns.get_or_insert_with(|| grass::sow_all(&mut meshes));
    let blades = paints.add(Paint::land(Kind::Grass, map.clone(), course));
    grass::spawn(&mut commands, lawns, blades, OfReplay);
    if let Some(course) = course {
        let look = Look::new(&mut meshes, &mut paints);
        let turn = Transform::from_rotation(stage_rotation());
        commands.spawn((OfReplay, turn, Visibility::default())).with_children(|stage| {
            course.spawn(stage, &mut meshes, &mut paints, map, &look);
        });
    } else {
        commands.spawn((
            OfReplay,
            Mesh3d(meshes.add(Plane3d::default().mesh().size(GROUND_SIZE, GROUND_SIZE))),
            MeshMaterial3d(paints.add(Paint::land(Kind::Ground, map, None))),
        ));
    }
}

pub fn spawn_surroundings(
    mut commands: Commands,
    replay: Res<CurrentReplay>,
    mut meshes: ResMut<Assets<Mesh>>,
    mut paints: ResMut<Assets<Paint>>,
) {
    commands.insert_resource(DirectionalLightShadowMap { size: 4096 });
    commands.spawn((
        DirectionalLight { shadow_maps_enabled: true, ..default() },
        CascadeShadowConfigBuilder {
            num_cascades: 2,
            first_cascade_far_bound: 5.0,
            maximum_distance: 30.0,
            ..default()
        }
        .build(),
        Transform::from_translation(paint::SUN).looking_at(Vec3::ZERO, Vec3::Y),
    ));
    let reach: f32 = replay.0.header.genome.blocks.iter().map(|b| b.size[0]).sum();
    let view = View {
        focus: Vec3::ZERO,
        yaw: 0.6,
        pitch: 0.20,
        distance: (1.0 + 1.1 * reach).clamp(1.3, 12.0),
        follow: true,
    };
    let camera = (
        Camera3d::default(),
        Msaa::Sample8,
        (Tonemapping::None, DebandDither::Disabled), // `look.wesl` does it
        Projection::from(PerspectiveProjection { fov: 0.55, near: 0.02, ..default() }),
        view.transform(),
        view,
    );
    // The sky goes wherever the camera goes.
    commands.spawn(camera).with_child((
        Mesh3d(meshes.add(Sphere::new(GROUND_SIZE))),
        MeshMaterial3d(paints.add(Paint::new(Kind::Sky))),
        NotShadowCaster,
        NoFrustumCulling,
    ));
}

/// An orbiting camera that can follow the creature.
#[derive(Component, Clone)]
pub struct View {
    pub focus: Vec3,
    pub yaw: f32,
    pub pitch: f32,
    pub distance: f32,
    pub follow: bool,
}

impl View {
    fn transform(&self) -> Transform {
        let turn = Quat::from_euler(EulerRot::YXZ, self.yaw, -self.pitch, 0.0);
        Transform::from_translation(self.focus + turn * Vec3::Z * self.distance).with_rotation(turn)
    }
}

/// True while a drag that started on the 3D view goes on; drags on the panels are not ours.
#[derive(Resource, Default)]
pub struct Orbiting(pub bool);

pub fn move_camera(
    time: Res<Time>,
    replay: Res<CurrentReplay>,
    shown: Res<Shown>,
    orbiting: Res<Orbiting>,
    motion: Res<AccumulatedMouseMotion>,
    scroll: Res<AccumulatedMouseScroll>,
    camera: Single<(&mut View, &mut Transform)>,
) {
    let (mut view, mut transform) = camera.into_inner();
    if orbiting.0 {
        view.yaw -= motion.delta.x * 0.006;
        view.pitch = (view.pitch + motion.delta.y * 0.006).clamp(0.03, 1.55);
    }
    let notches = match scroll.unit {
        MouseScrollUnit::Line => scroll.delta.y,
        MouseScrollUnit::Pixel => scroll.delta.y / 100.0,
    };
    view.distance = (view.distance * (-0.12 * notches).exp()).clamp(0.4, 40.0);
    // Another creature starts elsewhere: jump to it, even with a free camera.
    let arriving = replay.is_changed();
    if view.follow || arriving {
        let target = stage_rotation() * shown.0.center;
        // The center of mass shakes at every stroke; the camera only follows its drift.
        let share = if arriving { 1.0 } else { 1.0 - (-4.0 * time.delta_secs()).exp() };
        view.focus = view.focus.lerp(target, share);
    }
    *transform = view.transform();
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_stage_puts_up_on_top_and_keeps_forward() {
        let turn = stage_rotation();
        assert!((turn * Vec3::Z - Vec3::Y).length() < 1e-6);
        assert!((turn * Vec3::X - Vec3::X).length() < 1e-6);
    }

    #[test]
    fn bones_reach_the_muscles_they_hold() {
        assert_eq!(reach([0.0, 0.2], [0.05, 0.15].into_iter(), 0.01), (0.0, 0.2));
        let (from, to) = reach([0.03, 0.2], [0.01, 0.22].into_iter(), 0.01);
        assert!((from - 0.017).abs() < 1e-6 && (to - 0.213).abs() < 1e-6);
    }
}
