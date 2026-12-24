//! Measures the picture itself: where the drawn parts really end up.

use bevy::prelude::*;

use crate::{
    playback::Playback,
    replay::Replay,
    scene::{self, CurrentReplay, Part, Shown, Stage},
};

/// For every recorded frame, the world placement of what is drawn, brought back to the
/// simulator's axes. Little-endian f32 values, per frame: position then quaternion (w, x, y, z)
/// of each segment, both ends of each muscle, and the center of mass.
///
/// This goes through the same systems and transform tree as the window, not through the file,
/// so comparing it with the simulator checks the whole chain.
pub fn drawn_poses(replay: Replay) -> Vec<u8> {
    let (frames, rate) = (replay.frames().len(), replay.header.frame_rate);
    let mut app = App::new();
    app.add_plugins((MinimalPlugins, TransformPlugin))
        .init_resource::<Assets<Mesh>>()
        .init_resource::<Assets<StandardMaterial>>()
        .insert_resource(Shown(replay.pose(0.0)))
        .insert_resource(Playback::new(frames - 1, rate))
        .insert_resource(CurrentReplay(replay))
        .add_systems(Startup, scene::spawn_creature)
        .add_systems(Update, scene::show_pose);

    let mut output = Vec::new();
    for frame in 0..frames {
        app.world_mut().resource_mut::<Playback>().position = frame as f64;
        app.update();
        let world = app.world_mut();
        let stage = *world.query_filtered::<&GlobalTransform, With<Stage>>().single(world).unwrap();
        let back = stage.affine().inverse();
        let mut parts: Vec<_> = world.query::<(&Part, &GlobalTransform)>().iter(world).collect();
        parts.sort_by_key(|(part, _)| match part {
            Part::Segment(i) => (0, *i),
            Part::Muscle { index, .. } => (1, *index),
            Part::Center => (2, 0),
            Part::Plumb | Part::Ray { .. } => (3, 0),
        });
        for (part, drawn) in parts {
            let drawn = back * drawn.affine();
            let (scale, rotation, position) = drawn.to_scale_rotation_translation();
            let values = match part {
                Part::Segment(_) => {
                    let q = rotation;
                    [&position.to_array()[..], &[q.w, q.x, q.y, q.z]].concat()
                }
                Part::Muscle { .. } => {
                    let half = rotation * Vec3::Y * scale.y / 2.0;
                    [(position - half).to_array(), (position + half).to_array()].concat()
                }
                Part::Center => position.to_array().to_vec(),
                Part::Plumb | Part::Ray { .. } => continue,
            };
            output.extend(values.iter().flat_map(|v| v.to_le_bytes()));
        }
    }
    output
}
