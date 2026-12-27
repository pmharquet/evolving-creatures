//! Shows recorded runs of creatures.
//!
//!     viewer [FOLDER]                    follows the newest evolution under runs/, live
//!     viewer [FOLDER] --tree             the same, starting with the family tree
//!     viewer FILE                        plays one replay
//!     viewer FILE --screenshot OUT.png [--frame N]
//!     viewer FILE --poses OUT.bin        what the viewer would draw, frame by frame

mod check;
mod course;
mod food;
mod grass;
mod hud;
mod live;
mod muscle;
mod paint;
mod playback;
mod replay;
mod scene;
mod tree;

use std::{
    fs,
    path::{Path, PathBuf},
    process::ExitCode,
    thread,
    time::Duration,
};

use bevy::{
    ecs::{schedule::ScheduleConfigs, system::ScheduleSystem},
    prelude::*,
    render::{
        RenderPlugin,
        settings::{Backends, RenderCreation, WgpuSettings},
        view::screenshot::{Screenshot, save_to_disk},
    },
    window::WindowResolution,
};

use crate::{
    live::Watch,
    playback::Playback,
    replay::Replay,
    scene::{CurrentReplay, Marks, Orbiting, Shown},
    tree::Tree,
};

#[derive(Default)]
struct Options {
    path: Option<PathBuf>,
    screenshot: Option<PathBuf>,
    poses: Option<PathBuf>,
    frame: usize,
    tree: bool,
}

fn options() -> Result<Options, String> {
    let mut options = Options::default();
    let mut args = std::env::args().skip(1);
    while let Some(arg) = args.next() {
        let mut value = || args.next().ok_or(format!("{arg} needs a value"));
        match arg.as_str() {
            "--tree" => options.tree = true,
            "--screenshot" => options.screenshot = Some(value()?.into()),
            "--poses" => options.poses = Some(value()?.into()),
            "--frame" => options.frame = value()?.parse().map_err(|_| "--frame needs a number")?,
            _ if arg.starts_with('-') => return Err(format!("unknown option {arg}")),
            _ => options.path = Some(arg.into()),
        }
    }
    Ok(options)
}

/// Waits for the first creature of an evolution that has just started.
fn watch(root: &Path) -> (Watch, Replay) {
    let mut told = false;
    loop {
        if let Some(mut watch) = Watch::new(root)
            && let Some(replay) = watch.first()
        {
            return (watch, replay);
        }
        if !told {
            println!("waiting for a first creature under {}", root.display());
            told = true;
        }
        thread::sleep(Duration::from_secs(1));
    }
}

/// Everything that happens at each picture, in order.
fn systems() -> ScheduleConfigs<ScheduleSystem> {
    (
        hud::keyboard,
        tree::control,
        hud::mouse.run_if(not(tree::open)),
        live::follow,
        (scene::clear, scene::spawn_ground, scene::spawn_creature, hud::spawn_card)
            .chain()
            .run_if(resource_changed::<CurrentReplay>),
        hud::list_generations,
        tree::grow.run_if(tree::open),
        tree::draw,
        tick,
        scene::show_pose,
        scene::show_marks,
        scene::show_food,
        scene::move_camera.run_if(not(tree::open)),
        grass::follow,
        grass::part,
        hud::update,
    )
        .chain()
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
    let path = options
        .path
        .or_else(|| ["runs", "../runs"].map(PathBuf::from).into_iter().find(|p| p.is_dir()))
        .ok_or("no runs/ folder here: start an evolution first, or give a file")?;
    let (watched, replay) = if path.is_dir() {
        let (watch, replay) = watch(&path);
        (Some(watch), replay)
    } else {
        (None, Replay::load(&path).map_err(|e| e.to_string())?)
    };
    if let Some(output) = options.poses {
        return fs::write(&output, check::drawn_poses(replay))
            .map_err(|e| format!("cannot write {}: {e}", output.display()));
    }

    let mut playback = Playback::new(replay.last_frame(), replay.header.frame_rate);
    playback.repeat = watched.is_some();
    let title = live::title(&replay);
    let mut app = App::new();
    if let Some(watch) = watched {
        app.insert_resource(watch);
    }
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
    .add_plugins(paint::plugin)
    .insert_resource(Shown(replay.pose(0.0)))
    .insert_resource(CurrentReplay(replay))
    .insert_resource(playback)
    .init_resource::<Orbiting>()
    .init_resource::<Marks>()
    .insert_resource(Tree::new(options.tree))
    .add_systems(Startup, (scene::spawn_surroundings, hud::spawn_bar))
    .add_systems(Update, systems())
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
