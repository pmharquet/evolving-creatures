//! What is on stage: checkered ground, soft light, and a see-through creature.
//!
//! The style follows the 2013 videos of muscle-driven bipeds: gray checkerboard, pale horizon,
//! translucent flesh over blue bones, and muscles that turn from blue to red with effort.

use std::f32::consts::FRAC_PI_2;

use bevy::{
    asset::RenderAssetUsages,
    camera::Exposure,
    core_pipeline::tonemapping::Tonemapping,
    image::{ImageAddressMode, ImageFilterMode, ImageSampler, ImageSamplerDescriptor},
    input::mouse::{AccumulatedMouseMotion, AccumulatedMouseScroll, MouseScrollUnit},
    light::{CascadeShadowConfigBuilder, DirectionalLightShadowMap, NotShadowCaster},
    math::Affine2,
    prelude::*,
    render::render_resource::{Extent3d, TextureDimension, TextureFormat},
};

use crate::{
    playback::Playback,
    replay::{Anchor, Pose, RAYS, Replay},
};

pub const HORIZON: Color = Color::srgb(0.95, 0.96, 0.97);
const FLESH: Color = Color::srgba(0.62, 0.74, 0.86, 0.38);
const BONE: Color = Color::srgb(0.16, 0.42, 0.78);
const AT_REST: LinearRgba = LinearRgba::rgb(0.02, 0.10, 0.85);
const AT_WORK: LinearRgba = LinearRgba::rgb(0.85, 0.02, 0.01);
const ON_GROUND: Color = Color::srgba(0.95, 0.60, 0.10, 0.55);
const ON_WATER: Color = Color::srgba(0.05, 0.45, 0.95, 0.75);
const SIGHT: f32 = 5.0; // m; rays that go further see nothing
const GROUND_SIZE: f32 = 400.0;
const SQUARE: f32 = 0.5;
const TILE: u32 = 256; // pixels for two by two squares

#[derive(Resource)]
pub struct CurrentReplay(pub Replay);

/// The pose on screen, possibly between two recorded frames.
#[derive(Resource)]
pub struct Shown(pub Pose);

/// Parent of everything recorded. It turns the simulator's axes (z up) into Bevy's (y up), so
/// that its children keep the recorded numbers unchanged.
#[derive(Component)]
pub struct Stage;

#[derive(Component)]
pub enum Part {
    Segment(usize),
    Muscle {
        index: usize,
        ends: [Anchor; 2],
        radius: f32,
    },
    Center,
    /// Mark on the ground right below the center of mass.
    Plumb,
    /// One ray of an eye, in the order of the recording.
    Ray {
        index: usize,
        eye: Anchor,
        direction: Vec3,
    },
}

pub fn stage_rotation() -> Quat {
    Quat::from_rotation_x(-FRAC_PI_2)
}

pub fn muscle_color(activation: f32) -> Color {
    AT_REST.mix(&AT_WORK, activation.clamp(0.0, 1.0)).into()
}

fn organ_color(kind: &str) -> Color {
    match kind {
        "brain" => Color::srgb(0.93, 0.55, 0.65),
        "reserve" => Color::srgb(0.96, 0.75, 0.20),
        "memory" => Color::srgb(0.60, 0.42, 0.85),
        "ear" => Color::srgb(0.85, 0.45, 0.20),
        "float" => Color::srgb(0.92, 0.32, 0.20),
        _ => Color::srgb(0.35, 0.70, 0.45),
    }
}

pub fn spawn_creature(
    mut commands: Commands,
    replay: Res<CurrentReplay>,
    mut meshes: ResMut<Assets<Mesh>>,
    mut materials: ResMut<Assets<StandardMaterial>>,
) {
    let header = &replay.0.header;
    let flesh = materials.add(StandardMaterial {
        base_color: FLESH,
        alpha_mode: AlphaMode::Blend,
        perceptual_roughness: 0.45,
        ..default()
    });
    let bone = plain(&mut materials, BONE);
    let ball = meshes.add(Sphere::new(1.0).mesh().uv(32, 18));
    let rod = meshes.add(Cylinder::new(1.0, 1.0));

    let stage =
        commands.spawn((Stage, Transform::from_rotation(stage_rotation()), Visibility::default()));
    let stage = stage.id();
    let mut segments = Vec::new();
    for (i, segment) in header.genome.segments.iter().enumerate() {
        let (length, radius) = (segment.length, segment.radius);
        // Bevy's capsules and cylinders stand along y; segments lie along x from their joint.
        let along = Transform::from_xyz(length / 2.0, 0.0, 0.0)
            .with_rotation(Quat::from_rotation_z(-FRAC_PI_2));
        let entity = commands
            .spawn((Part::Segment(i), Transform::default(), Visibility::default(), ChildOf(stage)))
            .with_children(|parent| {
                parent.spawn((
                    Mesh3d(meshes.add(Capsule3d::new(radius, length))),
                    MeshMaterial3d(flesh.clone()),
                    along,
                ));
                let shaft = Vec3::new(0.24 * radius, length, 0.24 * radius);
                parent.spawn((
                    Mesh3d(rod.clone()),
                    MeshMaterial3d(bone.clone()),
                    along.with_scale(shaft),
                ));
                for x in [0.0, length] {
                    parent.spawn((
                        Mesh3d(ball.clone()),
                        MeshMaterial3d(bone.clone()),
                        Transform::from_xyz(x, 0.0, 0.0).with_scale(Vec3::splat(0.45 * radius)),
                    ));
                }
            })
            .id();
        segments.push(entity);
    }

    let mut index = 0;
    let mut eyes = 0;
    for organ in &header.genome.organs {
        let anchors = &header.anchors[&organ.id];
        if organ.kind == "muscle" {
            commands.spawn((
                Part::Muscle {
                    index,
                    ends: [anchors[0], anchors[1]],
                    radius: 0.004 + 0.0005 * organ.force.unwrap_or(100.0).sqrt(),
                },
                Mesh3d(rod.clone()),
                MeshMaterial3d(plain(&mut materials, muscle_color(0.0))),
                Transform::default(),
                ChildOf(stage),
            ));
            index += 1;
            continue;
        }
        let anchor = anchors[0];
        let place = Transform::from_translation(anchor.position.into());
        // Away from the axis of the segment.
        let outward = Vec3::from(anchor.position).with_x(0.0).normalize_or(Vec3::Z);
        let segment = &header.genome.segments[anchor.segment];
        if let Some(&room) = header.rooms.get(&organ.id) {
            // Inside the translucent flesh, as long as the room it takes along the bone.
            let radius = 0.7 * segment.radius;
            let round = radius.min(room / 2.0);
            let girth = radius / round;
            commands.spawn((
                Mesh3d(meshes.add(Capsule3d::new(round, room - 2.0 * round))),
                MeshMaterial3d(plain(&mut materials, organ_color(&organ.kind))),
                place
                    .with_rotation(Quat::from_rotation_z(-FRAC_PI_2))
                    .with_scale(Vec3::new(girth, 0.96, girth)),
                ChildOf(segments[anchor.segment]),
            ));
            continue;
        }
        // An eye is sunk in the flesh, its pupil level with the skin.
        let ball_radius = 0.028_f32.min(0.8 * segment.radius);
        let (mesh, color, size) = match organ.kind.as_str() {
            "eye" => (ball.clone(), Color::srgb(0.98, 0.98, 0.96), Vec3::splat(ball_radius)),
            "fin" => (
                // A blade that stands out from the segment.
                meshes.add(Cuboid::new(1.0, 1.0, 1.0)),
                Color::srgb(0.10, 0.62, 0.62),
                Vec3::new(0.20, 0.006, 0.15),
            ),
            "skin" => {
                // A thin sleeve around the whole segment.
                let sleeve = Capsule3d::new(1.06 * segment.radius, segment.length);
                commands.spawn((
                    Mesh3d(meshes.add(sleeve)),
                    MeshMaterial3d(materials.add(StandardMaterial {
                        base_color: Color::srgba(0.95, 0.70, 0.55, 0.30),
                        alpha_mode: AlphaMode::Blend,
                        ..default()
                    })),
                    Transform::from_xyz(segment.length / 2.0, 0.0, 0.0)
                        .with_rotation(Quat::from_rotation_z(-FRAC_PI_2)),
                    NotShadowCaster,
                    ChildOf(segments[anchor.segment]),
                ));
                continue;
            }
            kind => (ball.clone(), organ_color(kind), Vec3::splat(0.025)),
        };
        let skin = Vec3::from(anchor.position);
        let place = match organ.kind.as_str() {
            "fin" => place
                .with_translation(skin + 0.075 * outward)
                .with_rotation(Quat::from_rotation_arc(Vec3::Z, outward)),
            "eye" => place.with_translation(skin - 0.7 * ball_radius * outward),
            _ => place,
        };
        if organ.kind == "eye" {
            let directions = &header.rays[&organ.id];
            let middle: Vec3 = directions.iter().map(|d| Vec3::from(*d)).sum();
            commands.spawn((
                Mesh3d(ball.clone()),
                MeshMaterial3d(plain(&mut materials, Color::srgb(0.05, 0.05, 0.08))),
                Transform::from_translation(
                    place.translation + 0.7 * ball_radius * middle.normalize_or(outward),
                )
                .with_scale(Vec3::splat(0.5 * ball_radius)),
                ChildOf(segments[anchor.segment]),
            ));
            for (i, direction) in directions.iter().enumerate() {
                commands.spawn((
                    Part::Ray {
                        index: eyes * RAYS + i,
                        eye: anchor,
                        direction: Vec3::from(*direction),
                    },
                    Mesh3d(rod.clone()),
                    MeshMaterial3d(materials.add(StandardMaterial {
                        base_color: ON_GROUND,
                        alpha_mode: AlphaMode::Blend,
                        unlit: true,
                        ..default()
                    })),
                    Transform::default(),
                    NotShadowCaster,
                    ChildOf(stage),
                ));
            }
            eyes += 1;
        }
        commands.spawn((
            Mesh3d(mesh),
            MeshMaterial3d(plain(&mut materials, color)),
            place.with_scale(size),
            ChildOf(segments[anchor.segment]),
        ));
    }

    let mark =
        StandardMaterial { base_color: Color::srgb(0.10, 0.10, 0.12), unlit: true, ..default() };
    // Pulled about a tenth closer to the eye, so that no organ hides the center of mass.
    let on_top = StandardMaterial { depth_bias: 1_000_000.0, ..mark.clone() };
    commands.spawn((
        Part::Center,
        Mesh3d(ball),
        MeshMaterial3d(materials.add(on_top)),
        Transform::from_scale(Vec3::splat(0.014)),
        NotShadowCaster,
        ChildOf(stage),
    ));
    commands.spawn((
        Part::Plumb,
        Mesh3d(meshes.add(Annulus::new(0.022, 0.030))),
        MeshMaterial3d(materials.add(mark)),
        Transform::default(),
        NotShadowCaster,
        ChildOf(stage),
    ));
}

fn plain(materials: &mut Assets<StandardMaterial>, color: Color) -> Handle<StandardMaterial> {
    materials.add(StandardMaterial { base_color: color, perceptual_roughness: 0.6, ..default() })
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
    let place = |anchor: &Anchor| {
        let (position, rotation) = pose.segments[anchor.segment];
        position + rotation * Vec3::from(anchor.position)
    };
    for (part, mut transform, material) in &mut parts {
        match part {
            Part::Segment(i) => {
                (transform.translation, transform.rotation) = pose.segments[*i];
            }
            Part::Muscle { index, ends, radius } => {
                let (start, end) = (place(&ends[0]), place(&ends[1]));
                let line = end - start;
                *transform = Transform {
                    translation: start.midpoint(end),
                    rotation: Quat::from_rotation_arc(Vec3::Y, line.normalize_or(Vec3::Y)),
                    scale: Vec3::new(*radius, line.length(), *radius),
                };
                if let Some(mut m) = material.and_then(|m| materials.get_mut(&m.0)) {
                    m.base_color = muscle_color(pose.activations[*index]);
                }
            }
            Part::Center => transform.translation = pose.center,
            Part::Plumb => {
                let ground = replay.0.course.as_ref();
                let height = ground.map_or(0.0, |c| c.height(pose.center.x, pose.center.y));
                transform.translation = pose.center.with_z(height + 0.003);
            }
            Part::Ray { index, eye, direction } => {
                let (distance, wet) = pose.sights[*index];
                let (_, rotation) = pose.segments[eye.segment];
                let (start, direction) = (place(eye), rotation * *direction);
                // Rays that meet nothing are not drawn: they would hide the others.
                let width = if distance < SIGHT { 0.0018 } else { 0.0 };
                *transform = Transform {
                    translation: start + direction * distance / 2.0,
                    rotation: Quat::from_rotation_arc(Vec3::Y, direction),
                    scale: Vec3::new(width, distance, width),
                };
                if let Some(mut m) = material.and_then(|m| materials.get_mut(&m.0)) {
                    m.base_color = if wet { ON_WATER } else { ON_GROUND };
                }
            }
        }
    }
}

pub fn spawn_surroundings(
    mut commands: Commands,
    replay: Res<CurrentReplay>,
    mut meshes: ResMut<Assets<Mesh>>,
    mut materials: ResMut<Assets<StandardMaterial>>,
    mut images: ResMut<Assets<Image>>,
) {
    commands.insert_resource(ClearColor(HORIZON));
    commands.insert_resource(GlobalAmbientLight {
        color: Color::srgb(0.92, 0.95, 1.0),
        brightness: 380.0,
        ..default()
    });
    // A coarse shadow map, filtered: that is what makes the shadows soft.
    commands.insert_resource(DirectionalLightShadowMap { size: 1024 });
    commands.spawn((
        DirectionalLight { illuminance: 2_700.0, shadow_maps_enabled: true, ..default() },
        CascadeShadowConfigBuilder {
            num_cascades: 2,
            first_cascade_far_bound: 5.0,
            maximum_distance: 30.0,
            ..default()
        }
        .build(),
        Transform::from_xyz(-2.0, 5.0, 2.5).looking_at(Vec3::ZERO, Vec3::Y),
    ));
    let ground = StandardMaterial {
        base_color_texture: Some(images.add(checkerboard())),
        perceptual_roughness: 0.95,
        reflectance: 0.1,
        ..default()
    };
    if let Some(course) = &replay.0.course {
        commands
            .spawn((Transform::from_rotation(stage_rotation()), Visibility::default()))
            .with_children(|stage| {
                course.spawn(stage, &mut meshes, &mut materials, ground, SQUARE);
            });
    } else {
        commands.spawn((
            Mesh3d(meshes.add(Plane3d::default().mesh().size(GROUND_SIZE, GROUND_SIZE))),
            MeshMaterial3d(materials.add(StandardMaterial {
                uv_transform: Affine2::from_scale(Vec2::splat(GROUND_SIZE / (2.0 * SQUARE))),
                ..ground
            })),
        ));
    }

    let reach: f32 = replay.0.header.genome.segments.iter().map(|s| s.length + s.radius).sum();
    let view = View {
        focus: Vec3::ZERO,
        yaw: 0.6,
        pitch: 0.32,
        distance: (1.9 * reach).clamp(1.2, 12.0),
        follow: true,
    };
    commands.spawn((
        Camera3d::default(),
        Tonemapping::Linear,
        Exposure::default(),
        Projection::from(PerspectiveProjection { fov: 0.7, near: 0.02, ..default() }),
        DistanceFog {
            color: HORIZON,
            falloff: FogFalloff::Linear { start: 6.0, end: 45.0 },
            ..default()
        },
        view.transform(),
        view,
    ));
}

/// Two by two gray squares, with every smaller size precomputed: without them the far ground
/// would shimmer.
fn checkerboard() -> Image {
    let (light, dark) = (212u8, 176u8);
    let mut size = TILE;
    let mut data = Vec::new();
    let mut levels = 0;
    while size > 0 {
        for y in 0..size {
            for x in 0..size {
                let gray = if size == 1 {
                    light.midpoint(dark)
                } else if (2 * x / size + 2 * y / size).is_multiple_of(2) {
                    light
                } else {
                    dark
                };
                data.extend([gray, gray, gray.saturating_add(3), 255]);
            }
        }
        levels += 1;
        size /= 2;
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
    shown: Res<Shown>,
    orbiting: Res<Orbiting>,
    motion: Res<AccumulatedMouseMotion>,
    scroll: Res<AccumulatedMouseScroll>,
    camera: Single<(&mut View, &mut Transform)>,
    mut started: Local<bool>,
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
    if view.follow {
        let target = stage_rotation() * shown.0.center;
        // The center of mass shakes at every stroke; the camera only follows its drift.
        let share = if *started { 1.0 - (-4.0 * time.delta_secs()).exp() } else { 1.0 };
        view.focus = view.focus.lerp(target, share);
        *started = true;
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
    fn muscles_go_from_blue_to_red() {
        let (rest, work) = (muscle_color(0.0).to_linear(), muscle_color(1.0).to_linear());
        assert!(rest.blue > 0.5 && rest.red < 0.1);
        assert!(work.red > 0.5 && work.blue < 0.1);
    }
}
