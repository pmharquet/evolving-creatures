//! Measures the picture itself: where the drawn parts really end up.

use bevy::prelude::*;

use crate::{
    muscle,
    paint::Paint,
    playback::Playback,
    replay::Replay,
    scene::{self, CurrentReplay, Part, Shown, Stage},
};

/// For every recorded frame, the world placement of what is drawn, brought back to the
/// simulator's axes. Little-endian f32 values, per frame: position then quaternion (w, x, y, z)
/// of each block, where each muscle starts, passes its joint and ends, and the center of mass.
///
/// This goes through the same systems and transform tree as the window, not through the file,
/// so comparing it with the simulator checks the whole chain.
pub fn drawn_poses(replay: Replay) -> Vec<u8> {
    let (frames, rate) = (replay.frames().len(), replay.header.frame_rate);
    let mut app = App::new();
    app.add_plugins((MinimalPlugins, TransformPlugin))
        .init_resource::<Assets<Mesh>>()
        .init_resource::<Assets<StandardMaterial>>()
        .init_resource::<Assets<Paint>>()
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
        let mut query = world.query::<(&Part, &GlobalTransform, Option<&Mesh3d>)>();
        let mut parts: Vec<_> = query.iter(world).collect();
        parts.retain(|(part, ..)| order(part).is_some());
        parts.sort_by_key(|(part, ..)| order(part));
        for (part, drawn, mesh) in parts {
            let place = back * drawn.affine();
            let (_, q, position) = place.to_scale_rotation_translation();
            let mut values = position.to_array().to_vec();
            match part {
                Part::Block(_) => values.extend([q.w, q.x, q.y, q.z]),
                Part::Muscle { .. } => {
                    let mesh = world.resource::<Assets<Mesh>>().get(&mesh.unwrap().0).unwrap();
                    let points = muscle::landmarks(mesh).map(|p| place.transform_point3(p));
                    values = points.iter().flat_map(|p| p.to_array()).collect();
                }
                _ => {}
            }
            output.extend(values.iter().flat_map(|v| v.to_le_bytes()));
        }
    }
    output
}

fn order(part: &Part) -> Option<(usize, usize)> {
    match part {
        Part::Block(i) => Some((0, *i)),
        Part::Muscle { index, .. } => Some((1, *index)),
        Part::Center => Some((2, 0)),
        _ => None,
    }
}
