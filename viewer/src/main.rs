//! Plays back one recorded run of a creature.
//!
//!     viewer [FILE]                      the newest replay under runs/ by default
//!     viewer FILE --screenshot OUT.png [--frame N]
//!     viewer FILE --poses OUT.bin        what the viewer would draw, frame by frame

mod check;
mod hud;
mod playback;
mod replay;
mod scene;

use std::{
    fs,
    path::{Path, PathBuf},
    process::ExitCode,
};

use bevy::{
    prelude::*,
    render::{
        RenderPlugin,
        settings::{Backends, RenderCreation, WgpuSettings},
        view::screenshot::{Screenshot, save_to_disk},
    },
    window::WindowResolution,
};

use crate::{
    playback::Playback,
    replay::Replay,
    scene::{CurrentReplay, Orbiting, Shown},
};

#[derive(Default)]
struct Options {
    file: Option<PathBuf>,
    screenshot: Option<PathBuf>,
    poses: Option<PathBuf>,
    frame: usize,
}

fn options() -> Result<Options, String> {
    let mut options = Options::default();
    let mut args = std::env::args().skip(1);
    while let Some(arg) = args.next() {
        let mut value = || args.next().ok_or(format!("{arg} needs a value"));
        match arg.as_str() {
            "--screenshot" => options.screenshot = Some(value()?.into()),
            "--poses" => options.poses = Some(value()?.into()),
            "--frame" => options.frame = value()?.parse().map_err(|_| "--frame needs a number")?,
            _ if arg.starts_with('-') => return Err(format!("unknown option {arg}")),
            _ => options.file = Some(arg.into()),
        }
    }
    Ok(options)
}

/// The most recently written replay in `folder` or one of its folders.
fn newest(folder: &Path) -> Option<PathBuf> {
    let mut found = Vec::new();
    let mut folders = vec![folder.to_path_buf()];
    while let Some(folder) = folders.pop() {
        for entry in fs::read_dir(folder).into_iter().flatten().flatten() {
            let path = entry.path();
            if path.is_dir() {
                folders.push(path);
            } else if path.extension().is_some_and(|e| e == "replay") {
                found.push((entry.metadata().and_then(|m| m.modified()).ok(), path));
            }
        }
    }
    found.into_iter().max().map(|(_, path)| path)
}

/// On Windows, Vulkan loses up to 1 MB per second as long as the window is open, even when nothing
/// moves: 9 GB after two hours. DirectX does not. `WGPU_BACKEND` still chooses another one.
fn graphics() -> RenderCreation {
    let mut settings = WgpuSettings::default();
    if cfg!(windows) && std::env::var_os("WGPU_BACKEND").is_none() {
        settings.backends = Some(Backends::DX12);
    }
    settings.into()
}

fn run() -> Result<(), String> {
    let options = options()?;
    let file = options
        .file
        .or_else(|| ["runs", "../runs"].iter().find_map(|folder| newest(Path::new(folder))))
        .ok_or("no replay under runs/: train a creature first, or give a file")?;
    let replay = Replay::load(&file).map_err(|e| e.to_string())?;
    if let Some(output) = options.poses {
        return fs::write(&output, check::drawn_poses(replay))
            .map_err(|e| format!("cannot write {}: {e}", output.display()));
    }

    let mut playback = Playback::new(replay.last_frame(), replay.header.frame_rate);
    let title = format!("{} - evolving creatures", replay.header.genome.id);
    let mut app = App::new();
    let taking_picture = options.screenshot.is_some();
    if let Some(path) = options.screenshot {
        playback.step(options.frame as f64);
        app.insert_resource(Capture(path)).add_systems(Update, capture);
    }
    let window = Window { title, resolution: WindowResolution::new(1280, 760), ..default() };
    app.add_plugins(
        DefaultPlugins
            .set(WindowPlugin { primary_window: Some(window), ..default() })
            // A picture must wait for its shaders; the window opens without them.
            .set(RenderPlugin {
                synchronous_pipeline_compilation: taking_picture,
                render_creation: graphics(),
                ..default()
            }),
    )
    .insert_resource(Shown(replay.pose(0.0)))
    .insert_resource(CurrentReplay(replay))
    .insert_resource(playback)
    .init_resource::<Orbiting>()
    .add_systems(Startup, (scene::spawn_surroundings, scene::spawn_creature, hud::spawn))
    .add_systems(
        Update,
        (hud::keyboard, hud::mouse, tick, scene::show_pose, scene::move_camera, hud::update)
            .chain(),
    )
    .run();
    Ok(())
}

fn tick(time: Res<Time>, mut playback: ResMut<Playback>) {
    playback.advance(time.delta_secs_f64());
}

#[derive(Resource)]
struct Capture(PathBuf);

/// Lets the scene settle for a few frames, takes the picture, then leaves.
fn capture(
    mut commands: Commands,
    capture: Res<Capture>,
    mut exit: MessageWriter<AppExit>,
    mut frame: Local<u32>,
) {
    *frame += 1;
    if *frame == 30 {
        commands.spawn(Screenshot::primary_window()).observe(save_to_disk(capture.0.clone()));
    } else if *frame == 90 {
        exit.write(AppExit::Success);
    }
}

fn main() -> ExitCode {
    match run() {
        Ok(()) => ExitCode::SUCCESS,
        Err(message) => {
            eprintln!("{message}");
            ExitCode::FAILURE
        }
    }
}
