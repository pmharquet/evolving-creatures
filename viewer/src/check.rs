//! Measures the picture itself: where the drawn parts really end up.

use bevy::prelude::*;

use crate::{
    playback::Playback,
    replay::Replay,
    scene::{self, CurrentReplay, Part, Shown, Stage},
};

/// For every recorded frame, the world placement of what is drawn, brought back to the
/// simulator's axes. Little-endian f32 values, per frame: position then quaternion (w, x, y, z)
/// of each block, the points each muscle goes through, and the center of mass.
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
        parts.retain(|(part, _)| order(part).is_some());
        parts.sort_by_key(|(part, _)| order(part));
        for (part, drawn) in parts {
            let (_, q, position) = (back * drawn.affine()).to_scale_rotation_translation();
            let mut values = position.to_array().to_vec();
            if matches!(part, Part::Block(_)) {
                values.extend([q.w, q.x, q.y, q.z]);
            }
            output.extend(values.iter().flat_map(|v| v.to_le_bytes()));
        }
    }
    output
}

fn order(part: &Part) -> Option<(usize, usize)> {
    match part {
        Part::Block(i) => Some((0, *i)),
        Part::Stop(i) => Some((1, *i)),
        Part::Center => Some((2, 0)),
        _ => None,
    }
}
