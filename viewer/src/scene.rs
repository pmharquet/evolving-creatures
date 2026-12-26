//! What is on stage: gray tiles, soft light, and a see-through creature.
//!
//! The style follows the 2013 videos of muscle-driven bipeds: pale translucent blocks around blue
//! bones, and red muscles that hug these bones and swell with effort.

use std::f32::consts::{FRAC_PI_2, PI, TAU};

use bevy::{
    asset::RenderAssetUsages,
    camera::Exposure,
    core_pipeline::tonemapping::Tonemapping,
    image::{ImageAddressMode, ImageFilterMode, ImageSampler, ImageSamplerDescriptor},
    input::mouse::{AccumulatedMouseMotion, AccumulatedMouseScroll, MouseScrollUnit},
    light::{CascadeShadowConfigBuilder, DirectionalLightShadowMap, NotShadowCaster},
    math::Affine2,
    mesh::Indices,
    prelude::*,
    render::render_resource::{Extent3d, PrimitiveTopology, TextureDimension, TextureFormat},
};

use crate::{
    playback::Playback,
    replay::{Eye, Pose, RAYS, Replay, Spot},
};

pub const HORIZON: Color = Color::srgb(0.985, 0.99, 1.0);
const FLESH: Color = Color::srgba(0.66, 0.81, 0.94, 0.27);
const EDGE: Color = Color::srgba(0.45, 0.63, 0.80, 0.42);
const BONE: Color = Color::srgb(0.02, 0.30, 0.68);
const TENDON: Color = Color::srgb(0.80, 0.82, 0.84);
const AT_REST: LinearRgba = LinearRgba::rgb(0.22, 0.035, 0.035);
const AT_WORK: LinearRgba = LinearRgba::rgb(0.80, 0.03, 0.02);
const ON_GROUND: Color = Color::srgba(0.95, 0.60, 0.10, 0.55);
const ON_WATER: Color = Color::srgba(0.05, 0.45, 0.95, 0.75);
const EDGE_RADIUS: f32 = 0.0011; // m
const SIGHT: f32 = 5.0; // m; rays that go further see nothing
const GROUND_SIZE: f32 = 400.0;
const SQUARE: f32 = 0.5;
const TILE: u32 = 512; // pixels for two by two squares

#[derive(Resource)]
pub struct CurrentReplay(pub Replay);

/// The pose on screen, possibly between two recorded frames.
#[derive(Resource)]
pub struct Shown(pub Pose);

/// Leaves the stage with the replay it belongs to.
#[derive(Component)]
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
    /// One of the four points of each muscle, in order.
    Stop(usize),
    /// The piece of tendon that crosses a joint, from one block to the next.
    Crossing {
        ends: [Spot; 2],
        radius: f32,
    },
    /// The red part of a muscle.
    Belly {
        muscle: usize,
        radius: f32,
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

pub fn muscle_color(activation: f32) -> Color {
    AT_REST.mix(&AT_WORK, activation.clamp(0.0, 1.0)).into()
}

/// Stretches a rod one meter long and one meter wide between two points.
fn between(start: Vec3, end: Vec3, radius: f32) -> Transform {
    let line = end - start;
    Transform {
        translation: start.midpoint(end),
        rotation: Quat::from_rotation_arc(Vec3::Y, line.normalize_or(Vec3::Y)),
        scale: Vec3::new(radius, line.length(), radius),
    }
}

/// A muscle is thick in the middle and thin where it becomes tendon.
fn belly() -> Mesh {
    let (rings, sides) = (24, 20);
    let (mut positions, mut normals, mut indices) = (Vec::new(), Vec::new(), Vec::new());
    for ring in 0..=rings {
        let along = ring as f32 / rings as f32;
        let radius = 0.30 + 0.70 * (PI * along).sin().max(0.0).powf(0.8);
        for side in 0..=sides {
            let (sin, cos) = (TAU * side as f32 / sides as f32).sin_cos();
            positions.push([radius * cos, along - 0.5, radius * sin]);
            normals.push([cos, 0.0, sin]);
            if ring < rings && side < sides {
                let (near, far) = (ring * (sides + 1) + side, (ring + 1) * (sides + 1) + side);
                indices.extend([near, far, near + 1, near + 1, far, far + 1]);
            }
        }
    }
    Mesh::new(PrimitiveTopology::TriangleList, RenderAssetUsages::RENDER_WORLD)
        .with_inserted_attribute(Mesh::ATTRIBUTE_POSITION, positions)
        .with_inserted_attribute(Mesh::ATTRIBUTE_NORMAL, normals)
        .with_inserted_indices(Indices::U32(indices))
}

/// The twelve edges of a box around the origin.
fn edges(size: Vec3) -> impl Iterator<Item = (Vec3, Vec3)> {
    (0..12).map(move |i| {
        let (axis, half) = (i / 4, size / 2.0);
        let mut corner = Vec3::ZERO;
        corner[(axis + 1) % 3] = if i % 2 == 0 { 1.0 } else { -1.0 } * half[(axis + 1) % 3];
        corner[(axis + 2) % 3] = if i / 2 % 2 == 0 { 1.0 } else { -1.0 } * half[(axis + 2) % 3];
        let along = Vec3::AXES[axis] * half[axis];
        (corner - along, corner + along)
    })
}

/// Meshes and materials that many parts share.
struct Look {
    cube: Handle<Mesh>,
    rod: Handle<Mesh>,
    ball: Handle<Mesh>,
    belly: Handle<Mesh>,
    flesh: Handle<StandardMaterial>,
    edge: Handle<StandardMaterial>,
    bone: Handle<StandardMaterial>,
    tendon: Handle<StandardMaterial>,
    white: Handle<StandardMaterial>,
    black: Handle<StandardMaterial>,
}

impl Look {
    fn new(meshes: &mut Assets<Mesh>, materials: &mut Assets<StandardMaterial>) -> Self {
        let mut paint = |base_color: Color, perceptual_roughness: f32| {
            let see_through = base_color.alpha() < 1.0;
            let alpha_mode = if see_through { AlphaMode::Blend } else { AlphaMode::Opaque };
            materials.add(StandardMaterial {
                base_color,
                alpha_mode,
                perceptual_roughness,
                reflectance: 0.35,
                unlit: base_color == EDGE,
                ..default()
            })
        };
        Self {
            cube: meshes.add(Cuboid::new(1.0, 1.0, 1.0)),
            rod: meshes.add(Cylinder::new(1.0, 1.0)),
            ball: meshes.add(Sphere::new(1.0).mesh().uv(32, 18)),
            belly: meshes.add(belly()),
            flesh: paint(FLESH, 0.5),
            edge: paint(EDGE, 0.5),
            bone: paint(BONE, 0.45),
            tendon: paint(TENDON, 0.6),
            white: paint(Color::srgb(0.97, 0.97, 0.95), 0.25),
            black: paint(Color::srgb(0.04, 0.04, 0.06), 0.15),
        }
    }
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
) {
    let header = &replay.0.header;
    let look = Look::new(&mut meshes, &mut materials);
    let turn = Transform::from_rotation(stage_rotation());
    let stage = commands.spawn((Stage, OfReplay, turn, Visibility::default())).id();

    let mut blocks = Vec::new();
    for (i, block) in header.genome.blocks.iter().enumerate() {
        let size = Vec3::from(block.size);
        let middle = Vec3::X * (header.gap + size.x / 2.0);
        let entity = commands
            .spawn((Part::Block(i), Transform::default(), Visibility::default(), ChildOf(stage)))
            .with_children(|parent| {
                // Bones and muscles cast shadows; flesh lets light through.
                parent.spawn((
                    Mesh3d(look.cube.clone()),
                    MeshMaterial3d(look.flesh.clone()),
                    Transform::from_translation(middle).with_scale(size),
                    NotShadowCaster,
                ));
                for (start, end) in edges(size) {
                    parent.spawn((
                        Mesh3d(look.rod.clone()),
                        MeshMaterial3d(look.edge.clone()),
                        between(middle + start, middle + end, EDGE_RADIUS),
                        NotShadowCaster,
                    ));
                }
            })
            .id();
        blocks.push(entity);
    }
    let thickness = |spot: &Spot| {
        let [_, width, height] = header.genome.blocks[spot.block].size;
        width.min(height)
    };

    for [start, end] in &header.bones {
        let radius = (0.09 * thickness(start) + 0.004).clamp(0.005, 0.014);
        let (from, to) = (Vec3::from(start.position), Vec3::from(end.position));
        commands.entity(blocks[start.block]).with_children(|parent| {
            parent.spawn((
                Mesh3d(look.rod.clone()),
                MeshMaterial3d(look.bone.clone()),
                between(from, to, radius),
            ));
            for tip in [from, to] {
                parent.spawn((
                    Mesh3d(look.ball.clone()),
                    MeshMaterial3d(look.bone.clone()),
                    Transform::from_translation(tip).with_scale(Vec3::splat(1.12 * radius)),
                ));
            }
        });
    }

    for (index, stops) in header.muscles.iter().enumerate() {
        let points = stops.map(|stop| Vec3::from(stop.position));
        // Its red part lies along the longer of its two straight ends.
        let ends = [(0, 1), (2, 3)];
        let length = |(a, b): (usize, usize)| points[a].distance(points[b]);
        let (from, to) = if length(ends[0]) > length(ends[1]) { ends[0] } else { ends[1] };
        let radius = (0.0006 * header.genome.muscles[index].force.sqrt())
            .clamp(0.0045, 0.015)
            .min(0.17 * thickness(&stops[from]));
        let tendon = 0.34 * radius;
        for (a, b) in ends {
            commands.spawn((
                Mesh3d(look.rod.clone()),
                MeshMaterial3d(look.tendon.clone()),
                between(points[a], points[b], tendon),
                ChildOf(blocks[stops[a].block]),
            ));
        }
        for (i, stop) in stops.iter().enumerate() {
            commands.spawn((
                Part::Stop(4 * index + i),
                Mesh3d(look.ball.clone()),
                MeshMaterial3d(look.tendon.clone()),
                Transform::from_translation(points[i]).with_scale(Vec3::splat(1.2 * tendon)),
                ChildOf(blocks[stop.block]),
            ));
        }
        commands.spawn((
            Part::Crossing { ends: [stops[1], stops[2]], radius: tendon },
            Mesh3d(look.rod.clone()),
            MeshMaterial3d(look.tendon.clone()),
            Transform::default(),
            ChildOf(stage),
        ));
        let (low, high) =
            (points[from].lerp(points[to], 0.08), points[from].lerp(points[to], 0.92));
        commands.spawn((
            Part::Belly { muscle: index, radius },
            Mesh3d(look.belly.clone()),
            MeshMaterial3d(materials.add(StandardMaterial {
                base_color: muscle_color(0.0),
                perceptual_roughness: 0.5,
                ..default()
            })),
            between(low, high, radius),
            ChildOf(blocks[stops[from].block]),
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

    let mark =
        StandardMaterial { base_color: Color::srgb(0.10, 0.10, 0.12), unlit: true, ..default() };
    // Pulled about a tenth closer to the eye, so that nothing hides the center of mass.
    let on_top = StandardMaterial { depth_bias: 1_000_000.0, ..mark.clone() };
    commands.spawn((
        Part::Center,
        Mesh3d(look.ball),
        MeshMaterial3d(materials.add(on_top)),
        Transform::from_scale(Vec3::splat(0.010)),
        Visibility::Hidden,
        NotShadowCaster,
        ChildOf(stage),
    ));
    commands.spawn((
        Part::Plumb,
        Mesh3d(meshes.add(Annulus::new(0.022, 0.030))),
        MeshMaterial3d(materials.add(mark)),
        Transform::default(),
        Visibility::Hidden,
        NotShadowCaster,
        ChildOf(stage),
    ));
}

/// Sunk in the flesh, so that only its front comes out of the block.
fn spawn_eye(commands: &mut Commands, look: &Look, block: Entity, eye: &Eye, radius: f32) {
    let outward = Vec3::from(eye.outward);
    let center = Vec3::from(eye.spot.position) - 0.45 * radius * outward;
    for (material, place, size) in [
        (&look.white, center, radius),
        (&look.black, center + 0.62 * radius * outward, 0.55 * radius),
    ] {
        commands.spawn((
            Mesh3d(look.ball.clone()),
            MeshMaterial3d(material.clone()),
            Transform::from_translation(place).with_scale(Vec3::splat(size)),
            ChildOf(block),
        ));
    }
}

pub fn show_pose(
    replay: Res<CurrentReplay>,
    playback: Res<Playback>,
    mut shown: ResMut<Shown>,
    mut parts: Query<(&Part, &mut Transform, Option<&MeshMaterial3d<StandardMaterial>>)>,
    mut materials: ResMut<Assets<StandardMaterial>>,
) {
    shown.0 = replay.0.pose(playback.position);
    let pose = &shown.0;
    let place = |spot: &Spot| {
        let (position, rotation) = pose.blocks[spot.block];
        position + rotation * Vec3::from(spot.position)
    };
    let mut paint = |material: Option<&MeshMaterial3d<StandardMaterial>>, color: Color| {
        if let Some(mut m) = material.and_then(|m| materials.get_mut(&m.0)) {
            m.base_color = color;
        }
    };
    for (part, mut transform, material) in &mut parts {
        match part {
            Part::Block(i) => (transform.translation, transform.rotation) = pose.blocks[*i],
            Part::Stop(_) => {}
            Part::Crossing { ends: [start, end], radius } => {
                *transform = between(place(start), place(end), *radius);
            }
            Part::Belly { muscle, radius } => {
                let effort = pose.activations[*muscle];
                let swollen = radius * (1.0 + 0.25 * effort);
                (transform.scale.x, transform.scale.z) = (swollen, swollen);
                paint(material, muscle_color(effort));
            }
            Part::Center => transform.translation = pose.center,
            Part::Plumb => {
                let ground = replay.0.course.as_ref();
                let height = ground.map_or(0.0, |c| c.height(pose.center.x, pose.center.y));
                transform.translation = pose.center.with_z(height + 0.003);
            }
            Part::Ray { index, eye, direction } => {
                let (distance, wet) = pose.sights[*index];
                let direction = pose.blocks[eye.block].1 * *direction;
                // Rays that meet nothing are not drawn: they would hide the others.
                let radius = if distance < SIGHT { 0.0014 } else { 0.0 };
                let start = place(eye);
                *transform = between(start, start + direction * distance, radius);
                paint(material, if wet { ON_WATER } else { ON_GROUND });
            }
        }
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
    mut materials: ResMut<Assets<StandardMaterial>>,
    mut images: ResMut<Assets<Image>>,
    mut texture: Local<Option<Handle<Image>>>,
) {
    let texture = texture.get_or_insert_with(|| images.add(tiles())).clone();
    let ground = StandardMaterial {
        base_color_texture: Some(texture),
        perceptual_roughness: 0.95,
        reflectance: 0.05,
        ..default()
    };
    if let Some(course) = &replay.0.course {
        let turn = Transform::from_rotation(stage_rotation());
        commands.spawn((OfReplay, turn, Visibility::default())).with_children(|stage| {
            course.spawn(stage, &mut meshes, &mut materials, ground, SQUARE);
        });
    } else {
        commands.spawn((
            OfReplay,
            Mesh3d(meshes.add(Plane3d::default().mesh().size(GROUND_SIZE, GROUND_SIZE))),
            MeshMaterial3d(materials.add(StandardMaterial {
                uv_transform: Affine2::from_scale(Vec2::splat(GROUND_SIZE / (2.0 * SQUARE))),
                ..ground
            })),
        ));
    }
}

pub fn spawn_surroundings(mut commands: Commands, replay: Res<CurrentReplay>) {
    commands.insert_resource(ClearColor(HORIZON));
    commands.insert_resource(GlobalAmbientLight {
        color: Color::srgb(0.93, 0.96, 1.0),
        brightness: 520.0,
        ..default()
    });
    commands.insert_resource(DirectionalLightShadowMap { size: 4096 });
    commands.spawn((
        DirectionalLight { illuminance: 3_600.0, shadow_maps_enabled: true, ..default() },
        CascadeShadowConfigBuilder {
            num_cascades: 2,
            first_cascade_far_bound: 5.0,
            maximum_distance: 30.0,
            ..default()
        }
        .build(),
        Transform::from_xyz(-1.6, 4.0, 2.6).looking_at(Vec3::ZERO, Vec3::Y),
    ));
    let reach: f32 = replay.0.header.genome.blocks.iter().map(|b| b.size[0]).sum();
    let view = View {
        focus: Vec3::ZERO,
        yaw: 0.6,
        pitch: 0.20,
        distance: (1.0 + 1.1 * reach).clamp(1.3, 12.0),
        follow: true,
    };
    commands.spawn((
        Camera3d::default(),
        Msaa::Sample8,
        Tonemapping::Linear,
        Exposure::default(),
        Projection::from(PerspectiveProjection { fov: 0.55, near: 0.02, ..default() }),
        DistanceFog {
            color: HORIZON,
            falloff: FogFalloff::Linear { start: 12.0, end: 90.0 },
            ..default()
        },
        view.transform(),
        view,
    ));
}

/// Two by two gray tiles with a fine joint between them, and every smaller size computed ahead:
/// without these the far ground would shimmer.
fn tiles() -> Image {
    let mut size = TILE;
    let mut level: Vec<f32> = (0..size * size)
        .map(|i| {
            let (x, y, side) = (i % size, i / size, size / 2);
            let joint = [x % side, y % side].iter().any(|&k| k < 2 || k >= side - 2);
            match (joint, (x / side + y / side).is_multiple_of(2)) {
                (true, _) => 0.500,
                (_, true) => 0.600,
                _ => 0.555,
            }
        })
        .collect();
    let (mut data, mut levels) = (Vec::new(), 0);
    loop {
        for shade in &level {
            let gray = (shade * 255.0) as u8;
            data.extend([gray, gray, gray + 1, 255]);
        }
        levels += 1;
        if size == 1 {
            break;
        }
        let at = |x: u32, y: u32| level[(y * size + x) as usize];
        let half = size / 2;
        level = (0..half * half)
            .map(|i| (2 * (i % half), 2 * (i / half)))
            .map(|(x, y)| (at(x, y) + at(x + 1, y) + at(x, y + 1) + at(x + 1, y + 1)) / 4.0)
            .collect();
        size = half;
    }
    let extent = Extent3d { width: TILE, height: TILE, depth_or_array_layers: 1 };
    let mut image = Image::new_uninit(
        extent,
        TextureDimension::D2,
        TextureFormat::Rgba8UnormSrgb,
        RenderAssetUsages::RENDER_WORLD,
    );
    image.data = Some(data);
    image.texture_descriptor.mip_level_count = levels;
    image.sampler = ImageSampler::Descriptor(ImageSamplerDescriptor {
        address_mode_u: ImageAddressMode::Repeat,
        address_mode_v: ImageAddressMode::Repeat,
        mag_filter: ImageFilterMode::Linear,
        min_filter: ImageFilterMode::Linear,
        mipmap_filter: ImageFilterMode::Linear,
        anisotropy_clamp: 16,
        ..default()
    });
    image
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
    fn muscles_redden_with_effort() {
        let (rest, work) = (muscle_color(0.0).to_linear(), muscle_color(1.0).to_linear());
        assert!(work.red > 3.0 * rest.red && work.blue <= rest.blue);
    }

    #[test]
    fn a_box_has_twelve_edges_of_the_right_lengths() {
        let size = Vec3::new(0.4, 0.2, 0.1);
        let lengths: Vec<f32> = edges(size).map(|(a, b)| a.distance(b)).collect();
        assert_eq!(lengths.len(), 12);
        assert!((lengths.iter().sum::<f32>() - 4.0 * size.element_sum()).abs() < 1e-5);
        assert!(edges(size).all(|(a, b)| a.abs() == size / 2.0 && b.abs() == size / 2.0));
    }
}
