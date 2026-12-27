//! Panels over the 3D view: who the creature is, how it is doing, how far its run has got, and the
//! playback bar.

use std::ops::Range;

use bevy::{prelude::*, ui::RelativeCursorPosition};

use crate::{
    live::{Champion, Watch},
    muscle,
    playback::Playback,
    replay::{Genome, Pose, Unit},
    scene::{CurrentReplay, Marks, OfReplay, Orbiting, Shown, View},
    tree::Tree,
};

pub const INK: Color = Color::srgb(0.071, 0.153, 0.184);
pub const FAINT: Color = Color::srgb(0.290, 0.380, 0.410);
pub const PANEL: Color = Color::srgba(0.925, 0.918, 0.890, 0.92);
const TRACK: Color = Color::srgb(0.780, 0.790, 0.760);
pub const ACCENT: Color = Color::srgb(0.130, 0.400, 0.440);
const CHOSEN: Color = Color::srgba(0.130, 0.400, 0.440, 0.16);
/// Where the playback is, and a line of descent in the family tree.
pub const CORAL: Color = Color::srgb(0.780, 0.250, 0.160);
const KNOB: f32 = 16.0;
// At once in the list; more would run into the playback bar.
const LISTED: usize = 9; // generations
const ALIKE: usize = 8; // species of the generation on stage
const HELP: &str = "Space play    Left/Right frame    Up/Down speed    Home restart    \
                    F follow    C center of mass    V sight    Drag orbit    Wheel zoom";

/// Text that changes during playback.
#[derive(Component, Clone, Copy, PartialEq)]
pub enum Live {
    Distance,
    Meals,
    Speed,
    Energy,
    Ground,
    Clock,
    Pace,
    PlayButton,
    Follow,
}

#[derive(Component)]
pub enum Bar {
    Energy,
    Timeline,
    /// Of the run being watched.
    Progress(f32),
}

#[derive(Component)]
pub struct MuscleDot(usize);

/// What can be clicked.
#[derive(Component, Clone, Copy, PartialEq)]
pub enum Control {
    Play,
    Timeline,
    Generation(u32),
    /// The best of a species, in a generation.
    Species(u32, usize),
    /// Follow the newest generation.
    Newest,
    Tree,
}

/// The list of generations of a run being watched.
#[derive(Component)]
pub struct Generations;

/// Areas where dragging must not turn the camera.
#[derive(Component)]
pub struct Panel;

pub fn text(content: impl Into<String>, size: f32, color: Color) -> impl Bundle {
    (Text::new(content), TextFont::from_font_size(size), TextColor(color))
}

fn panel(node: Node) -> impl Bundle {
    let node = Node {
        position_type: PositionType::Absolute,
        border_radius: BorderRadius::all(px(10)),
        ..node
    };
    (Panel, RelativeCursorPosition::default(), BackgroundColor(PANEL), node)
}

fn row() -> Node {
    Node { justify_content: JustifyContent::SpaceBetween, column_gap: px(24), ..default() }
}

/// A thin horizontal gauge, filled by `update` below.
fn gauge(parent: &mut ChildSpawnerCommands, bar: Bar, height: f32) {
    let knob = matches!(bar, Bar::Timeline);
    let radius = BorderRadius::all(px(height / 2.0));
    parent
        .spawn((
            Node { width: percent(100), height: px(height), border_radius: radius, ..default() },
            BackgroundColor(TRACK),
        ))
        .with_children(|track| {
            let mut filled = track.spawn((
                bar,
                Node {
                    width: percent(0),
                    height: percent(100),
                    border_radius: radius,
                    ..default()
                },
                BackgroundColor(ACCENT),
            ));
            if knob {
                filled.with_child((
                    Node {
                        position_type: PositionType::Absolute,
                        right: px(-KNOB / 2.0),
                        top: px((height - KNOB) / 2.0),
                        width: px(KNOB),
                        height: px(KNOB),
                        border_radius: BorderRadius::MAX,
                        ..default()
                    },
                    BackgroundColor(CORAL),
                ));
            }
        });
}

/// What the body is made of, one kind of part per line.
fn describe(genome: &Genome) -> Vec<String> {
    let count = |n: usize, name: &str| format!("{n} {name}{}", if n > 1 { "s" } else { "" });
    let mut lines = vec![count(genome.blocks.len(), "block")];
    for kind in ["eye", "balance", "touch"] {
        let found = genome.senses.iter().filter(|s| s.kind == kind).count();
        if found > 0 {
            lines.push(if kind == "eye" { count(found, kind) } else { format!("{kind} x{found}") });
        }
    }
    let forces = || genome.muscles.iter().map(|m| m.force);
    if let (Some(weak), Some(strong)) = (forces().reduce(f32::min), forces().reduce(f32::max)) {
        let muscles = count(genome.muscles.len(), "muscle");
        lines.push(format!("{muscles}, {weak:.0} to {strong:.0} N"));
    }
    lines
}

/// Who is on stage.
pub fn spawn_card(mut commands: Commands, replay: Res<CurrentReplay>) {
    let header = &replay.0.header;
    let genome = &header.genome;
    let card = Node {
        left: px(16),
        top: px(16),
        width: px(290),
        padding: UiRect::all(px(16)),
        flex_direction: FlexDirection::Column,
        row_gap: px(6),
        ..default()
    };
    commands.spawn((OfReplay, panel(card))).with_children(|card| {
        card.spawn(text(genome.id.clone(), 22.0, INK));
        let origin = match &genome.parent {
            Some(parent) => format!("generation {}, child of {parent}", genome.generation),
            None => format!("generation {}", genome.generation),
        };
        card.spawn(text(origin, 13.0, FAINT));

        let mut line = |label: &str, value: String, live: Option<Live>| {
            card.spawn(row()).with_children(|r| {
                r.spawn(text(label, 14.0, FAINT));
                let mut value = r.spawn(text(value, 14.0, INK));
                if let Some(live) = live {
                    value.insert(live);
                }
            });
        };
        let score = &header.score;
        let (unit, runs) = (header.unit(), score.runs);
        let label = match unit {
            Unit::Meters => format!("Score, median of {runs}"),
            Unit::Meals => format!("Score, mean of {runs}"),
        };
        line(&label, unit.write(score.value), None);
        line("Weight", format!("{:.2} kg", header.mass), None);
        match unit {
            Unit::Meters => line("Distance", String::new(), Some(Live::Distance)),
            Unit::Meals => line("Meals", String::new(), Some(Live::Meals)),
        }
        line("Speed", String::new(), Some(Live::Speed));
        if replay.0.course.is_some() {
            line("Ground", String::new(), Some(Live::Ground));
        }
        line("Energy", String::new(), Some(Live::Energy));
        gauge(card, Bar::Energy, 6.0);

        card.spawn(Node { height: px(4), ..default() });
        for line in describe(genome) {
            card.spawn(text(line, 13.0, INK));
        }
        let dots =
            Node { flex_wrap: FlexWrap::Wrap, column_gap: px(6), row_gap: px(6), ..default() };
        card.spawn(dots).with_children(|r| {
            for muscle in 0..genome.muscles.len() {
                let round = BorderRadius::MAX;
                r.spawn((
                    Node { width: px(10), height: px(10), border_radius: round, ..default() },
                    BackgroundColor(TRACK),
                    MuscleDot(muscle),
                ));
            }
        });
    });
}

pub fn spawn_bar(mut commands: Commands) {
    let bar = Node {
        left: px(16),
        right: px(16),
        bottom: px(16),
        padding: UiRect::axes(px(16), px(10)),
        flex_direction: FlexDirection::Column,
        row_gap: px(6),
        ..default()
    };
    commands.spawn(panel(bar)).with_children(|bar| {
        bar.spawn(Node { align_items: AlignItems::Center, column_gap: px(16), ..default() })
            .with_children(|r| {
                r.spawn((
                    Control::Play,
                    RelativeCursorPosition::default(),
                    Node {
                        width: px(72),
                        height: px(28),
                        align_items: AlignItems::Center,
                        justify_content: JustifyContent::Center,
                        border_radius: BorderRadius::all(px(6)),
                        ..default()
                    },
                    BackgroundColor(ACCENT),
                ))
                .with_children(|b| {
                    b.spawn((Live::PlayButton, text("", 14.0, Color::WHITE)));
                });
                r.spawn((Live::Pace, text("", 14.0, INK), Node { width: px(52), ..default() }));
                // Taller than the gauge it holds, so that it is easy to click.
                r.spawn((
                    Control::Timeline,
                    RelativeCursorPosition::default(),
                    Node {
                        flex_grow: 1.0,
                        height: px(28),
                        align_items: AlignItems::Center,
                        ..default()
                    },
                ))
                .with_children(|t| gauge(t, Bar::Timeline, 4.0));
                r.spawn((Live::Clock, text("", 14.0, INK)));
            });
        bar.spawn(row()).with_children(|r| {
            r.spawn(text(HELP, 12.0, FAINT));
            r.spawn((Live::Follow, text("", 12.0, FAINT)));
        });
    });
}

/// The part of a list to show, so that the line at `place` stays in sight.
fn window(length: usize, place: usize, room: usize) -> Range<usize> {
    let last = length.min((place + room / 2).max(room));
    last.saturating_sub(room)..last
}

/// How far the run has got, then one line per generation, newest first, with its best creature.
/// Under the one on stage, the best of each species. Drawn again at every change.
pub fn list_generations(
    mut commands: Commands,
    watch: Option<Res<Watch>>,
    old: Query<Entity, With<Generations>>,
) {
    let Some(watch) = watch.filter(|w| w.is_changed()) else { return };
    for entity in &old {
        commands.entity(entity).despawn();
    }
    let Some(shown) = watch.wanted() else { return };

    let list = Node {
        right: px(16),
        top: px(16),
        width: px(270),
        padding: UiRect::all(px(12)),
        flex_direction: FlexDirection::Column,
        row_gap: px(2),
        ..default()
    };
    let line = |padding| Node {
        justify_content: JustifyContent::SpaceBetween,
        align_items: AlignItems::Center,
        column_gap: px(10),
        padding,
        border_radius: BorderRadius::all(px(6)),
        ..default()
    };
    let column = |width| Node { width: px(width), ..default() };
    let score = |champion: &Champion, size, ink| {
        let score = text(champion.unit.write(champion.score), size, ink);
        (score, TextLayout::justify(Justify::Right), column(68))
    };
    commands.spawn((Generations, panel(list))).with_children(|list| {
        list.spawn(line(UiRect::new(px(8), px(0), px(0), px(6)))).with_children(|r| {
            r.spawn(text(watch.name(), 14.0, INK));
            r.spawn(Node { column_gap: px(6), ..default() }).with_children(|r| {
                let live = watch.chosen.is_none();
                for (control, label, lit) in
                    [(Control::Tree, "Tree", false), (Control::Newest, "Live", live)]
                {
                    r.spawn((
                        control,
                        RelativeCursorPosition::default(),
                        line(UiRect::axes(px(10), px(4))),
                        BackgroundColor(if lit { ACCENT } else { TRACK }),
                    ))
                    .with_child(text(
                        label,
                        13.0,
                        if lit { Color::WHITE } else { FAINT },
                    ));
                }
            });
        });
        if let Some(progress) = &watch.progress {
            let node = Node {
                flex_direction: FlexDirection::Column,
                row_gap: px(5),
                padding: UiRect::new(px(8), px(8), px(0), px(10)),
                ..default()
            };
            list.spawn(node).with_children(|p| {
                p.spawn(row()).with_children(|r| {
                    r.spawn(text(&progress.generation, 13.0, INK));
                    r.spawn(text(format!("{:.0} %", 100.0 * progress.share), 13.0, INK));
                });
                gauge(p, Bar::Progress(progress.share), 5.0);
                p.spawn(row()).with_children(|r| {
                    r.spawn(text(&progress.births, 12.0, FAINT));
                    r.spawn(text(&progress.left, 12.0, FAINT));
                });
            });
        }
        let newest_first: Vec<_> = watch.generations.iter().rev().collect();
        let place = newest_first.iter().position(|g| g[0].generation == shown.generation);
        for species in &newest_first[window(newest_first.len(), place.unwrap_or(0), LISTED)] {
            let best = &species[0];
            let open = best.generation == shown.generation;
            list.spawn((
                Control::Generation(best.generation),
                RelativeCursorPosition::default(),
                line(UiRect::axes(px(8), px(4))),
                BackgroundColor(if open { CHOSEN } else { Color::NONE }),
            ))
            .with_children(|r| {
                r.spawn((text(format!("Gen {}", best.generation), 13.0, FAINT), column(104)));
                r.spawn((text(&best.id, 13.0, INK), column(42)));
                r.spawn(score(best, 13.0, INK));
            });
            if !open {
                continue;
            }
            let place = species.iter().position(|c| c.blocks == shown.blocks).unwrap_or(0);
            let listed = window(species.len(), place, ALIKE);
            let others = species.len() - listed.len();
            for champion in &species[listed] {
                let here = champion.blocks == shown.blocks;
                let ink = if here { ACCENT } else { FAINT };
                let name = format!("#{:<4}{} blocks", champion.species, champion.blocks.len());
                list.spawn((
                    Control::Species(champion.generation, champion.species),
                    RelativeCursorPosition::default(),
                    line(UiRect::new(px(8), px(8), px(2), px(2))),
                ))
                .with_children(|r| {
                    r.spawn((text(name, 12.0, ink), column(104)));
                    r.spawn((text(&champion.id, 12.0, ink), column(42)));
                    r.spawn(score(champion, 12.0, ink));
                });
            }
            if others > 0 {
                list.spawn(line(UiRect::new(px(8), px(8), px(2), px(4)))).with_child(text(
                    format!("and {others} others"),
                    12.0,
                    FAINT,
                ));
            }
        }
        list.spawn(line(UiRect::new(px(8), px(8), px(6), px(0)))).with_children(|r| {
            r.spawn(text("PgUp/PgDn", 11.0, FAINT));
            r.spawn(text("S species", 11.0, FAINT));
            r.spawn(text("L live", 11.0, FAINT));
            r.spawn(text("T tree", 11.0, FAINT));
        });
    });
}

pub fn keyboard(
    keys: Res<ButtonInput<KeyCode>>,
    mut playback: ResMut<Playback>,
    mut view: Single<&mut View>,
    mut marks: ResMut<Marks>,
    mut watch: Option<ResMut<Watch>>,
) {
    for key in keys.get_just_pressed() {
        match key {
            KeyCode::Space => playback.toggle(),
            KeyCode::ArrowRight => playback.step(1.0),
            KeyCode::ArrowLeft => playback.step(-1.0),
            KeyCode::ArrowUp => playback.faster(),
            KeyCode::ArrowDown => playback.slower(),
            KeyCode::Home => playback.seek(0.0),
            KeyCode::KeyF => view.follow = !view.follow,
            KeyCode::KeyC => marks.center = !marks.center,
            KeyCode::KeyV => marks.sight = !marks.sight,
            KeyCode::PageUp | KeyCode::PageDown | KeyCode::KeyS | KeyCode::KeyL => {
                if let Some(watch) = &mut watch {
                    match key {
                        KeyCode::KeyL => watch.follow_run(),
                        KeyCode::KeyS => watch.next_species(),
                        _ => watch.turn(*key == KeyCode::PageUp),
                    }
                }
            }
            _ => {}
        }
    }
}

#[expect(clippy::too_many_arguments)]
pub fn mouse(
    buttons: Res<ButtonInput<MouseButton>>,
    controls: Query<(&Control, &RelativeCursorPosition)>,
    panels: Query<&RelativeCursorPosition, With<Panel>>,
    mut playback: ResMut<Playback>,
    mut watch: Option<ResMut<Watch>>,
    mut tree: ResMut<Tree>,
    mut orbiting: ResMut<Orbiting>,
    mut scrubbing: Local<bool>,
) {
    let any = [MouseButton::Left, MouseButton::Right];
    if buttons.any_just_pressed(any) {
        orbiting.0 = !panels.iter().any(|p| p.cursor_over);
    }
    if !buttons.any_pressed(any) {
        orbiting.0 = false;
    }
    let pressed = buttons.just_pressed(MouseButton::Left);
    *scrubbing &= buttons.pressed(MouseButton::Left);
    for (control, cursor) in &controls {
        match control {
            Control::Play if pressed && cursor.cursor_over => playback.toggle(),
            Control::Timeline => {
                *scrubbing |= pressed && cursor.cursor_over;
                if let (true, Some(at)) = (*scrubbing, cursor.normalized) {
                    playback.seek(f64::from(at.x) + 0.5);
                }
            }
            _ if pressed && cursor.cursor_over => {
                if let Some(watch) = &mut watch {
                    match *control {
                        Control::Tree => tree.open = true,
                        Control::Generation(generation) => watch.pick(generation, None),
                        Control::Species(generation, species) => {
                            watch.pick(generation, Some(species));
                        }
                        _ => watch.follow_run(),
                    }
                }
            }
            _ => {}
        }
    }
}

pub fn update(
    replay: Res<CurrentReplay>,
    playback: Res<Playback>,
    shown: Res<Shown>,
    view: Single<&View>,
    mut texts: Query<(&Live, &mut Text)>,
    mut bars: Query<(&Bar, &mut Node)>,
    mut dots: Query<(&MuscleDot, &mut BackgroundColor)>,
) {
    let (replay, pose) = (&replay.0, &shown.0);
    for (live, mut text) in &mut texts {
        let content = match live {
            Live::Distance => format!("{:.2} m", replay.distance(pose)),
            Live::Meals => {
                format!("{} of {}", replay.meals(playback.position as usize), replay.food().len())
            }
            Live::Speed => {
                let before = replay.pose(playback.position - 50.0);
                format!("{:.2} m/s", speed(&before, pose, &playback, replay.header.unit()))
            }
            Live::Energy => format!("{:.0} of {:.0} J", pose.energy.max(0.0), replay.header.energy),
            Live::Ground => replay
                .course
                .as_ref()
                .map_or("", |c| c.kind(pose.center.x, pose.center.y))
                .to_string(),
            Live::Clock => format!("{:.2} / {:.1} s", playback.seconds(), playback.duration()),
            Live::Pace => format!("x{}", playback.speed()),
            Live::PlayButton => if playback.playing { "Pause" } else { "Play" }.into(),
            Live::Follow => if view.follow { "Camera follows" } else { "Camera free" }.into(),
        };
        text.set_if_neq(Text(content));
    }
    for (bar, mut node) in &mut bars {
        let share = match bar {
            Bar::Energy => pose.energy / replay.header.energy,
            Bar::Timeline => playback.share() as f32,
            Bar::Progress(share) => *share,
        };
        node.width = percent(100.0 * share.clamp(0.0, 1.0));
    }
    for (dot, mut color) in &mut dots {
        color.0 = muscle::color(pose.activations[dot.0]);
    }
}

/// Mean speed over the last second, since the raw one jumps at every stroke: forward on a course,
/// whatever the direction in a meadow.
fn speed(before: &Pose, now: &Pose, playback: &Playback, unit: Unit) -> f32 {
    let seconds = playback.seconds().min(1.0) as f32;
    let way = (now.center - before.center).truncate();
    let covered = if unit == Unit::Meals { way.length() } else { way.x };
    if seconds > 0.0 { covered / seconds } else { 0.0 }
}

#[cfg(test)]
mod tests {
    use std::time::Duration;

    use bevy::{
        input::mouse::{AccumulatedMouseMotion, AccumulatedMouseScroll},
        time::TimeUpdateStrategy,
    };

    use super::*;
    use crate::{
        live::tests::{folder, write, write_as},
        paint::Paint,
        replay::{Block, Muscle, Sense, tests::sample},
        scene::{Part, Stage},
        tree::{self, tests::write_archive},
    };

    /// The real panels and controls, without a window. The sample run has two frames.
    fn app() -> App {
        let replay = sample();
        let mut app = App::new();
        app.add_plugins(MinimalPlugins)
            // Time stands still: only the user moves the playback.
            .insert_resource(TimeUpdateStrategy::ManualDuration(Duration::ZERO))
            .init_resource::<Assets<Mesh>>()
            .init_resource::<Assets<StandardMaterial>>()
            .init_resource::<Assets<Paint>>()
            .init_resource::<Assets<Image>>()
            .init_resource::<AccumulatedMouseMotion>()
            .init_resource::<AccumulatedMouseScroll>()
            .init_resource::<ButtonInput<KeyCode>>()
            .init_resource::<ButtonInput<MouseButton>>()
            .init_resource::<Orbiting>()
            .init_resource::<Marks>()
            .init_resource::<Tree>()
            .insert_resource(Shown(replay.pose(0.0)))
            .insert_resource(Playback::new(100, 50.0))
            .insert_resource(CurrentReplay(replay))
            .add_systems(Startup, spawn_bar)
            .add_systems(Update, crate::systems());
        let view = View { focus: Vec3::ZERO, yaw: 0.0, pitch: 0.3, distance: 2.0, follow: true };
        app.world_mut().spawn(view);
        app.update();
        app
    }

    fn press(app: &mut App, key: KeyCode) {
        app.world_mut().resource_mut::<ButtonInput<KeyCode>>().press(key);
        app.update();
        app.world_mut().resource_mut::<ButtonInput<KeyCode>>().reset_all();
    }

    fn cursor<F: bevy::ecs::query::QueryFilter>(app: &mut App, which: Option<Control>, x: f32) {
        let mut found =
            app.world_mut().query_filtered::<(&mut RelativeCursorPosition, Option<&Control>), F>();
        for (mut cursor, control) in found.iter_mut(app.world_mut()) {
            cursor.cursor_over = control.copied() == which;
            cursor.normalized = Some(Vec2::new(x, 0.0));
        }
    }

    fn click(app: &mut App) {
        let mut buttons = app.world_mut().resource_mut::<ButtonInput<MouseButton>>();
        buttons.release(MouseButton::Left); // left down by the previous click
        buttons.press(MouseButton::Left);
        app.update();
        app.world_mut().resource_mut::<ButtonInput<MouseButton>>().clear();
    }

    fn shown(app: &mut App, wanted: Live) -> String {
        let mut texts = app.world_mut().query::<(&Live, &Text)>();
        texts.iter(app.world()).find(|(live, _)| **live == wanted).unwrap().1.0.clone()
    }

    #[test]
    fn keys_drive_the_playback() {
        let mut app = app();
        assert_eq!(shown(&mut app, Live::PlayButton), "Pause");
        press(&mut app, KeyCode::Space);
        assert_eq!(shown(&mut app, Live::PlayButton), "Play");
        press(&mut app, KeyCode::ArrowRight);
        assert_eq!(shown(&mut app, Live::Clock), "0.02 / 2.0 s");
        assert_eq!(shown(&mut app, Live::Distance), "1.00 m");
        assert_eq!(shown(&mut app, Live::Energy), "800 of 1000 J");
        press(&mut app, KeyCode::ArrowDown);
        assert_eq!(shown(&mut app, Live::Pace), "x0.5");
        press(&mut app, KeyCode::KeyF);
        assert_eq!(shown(&mut app, Live::Follow), "Camera free");
        press(&mut app, KeyCode::Home);
        assert_eq!(shown(&mut app, Live::Distance), "0.00 m");
    }

    #[test]
    fn the_timeline_is_dragged_and_leaves_the_camera_alone() {
        let mut app = app();
        cursor::<With<Panel>>(&mut app, None, 0.0);
        cursor::<With<Control>>(&mut app, Some(Control::Timeline), 0.25);
        click(&mut app);
        assert_eq!(app.world().resource::<Playback>().position, 75.0);
        // Still held, even once the pointer has left the bar.
        cursor::<With<Control>>(&mut app, None, -0.4);
        app.update();
        assert_eq!(app.world().resource::<Playback>().position, 10.0);
        assert!(!app.world().resource::<Orbiting>().0);
    }

    #[test]
    fn the_button_pauses() {
        let mut app = app();
        cursor::<With<Control>>(&mut app, Some(Control::Play), 0.0);
        click(&mut app);
        assert!(!app.world().resource::<Playback>().playing);
    }

    #[test]
    fn the_line_on_stage_stays_in_a_long_list() {
        assert_eq!(window(3, 1, 8), 0..3);
        assert_eq!(window(20, 0, 8), 0..8);
        assert_eq!(window(20, 10, 8), 6..14);
        assert_eq!(window(20, 19, 8), 12..20);
    }

    #[test]
    fn marks_appear_on_demand() {
        let mut app = app();
        let visible = |app: &mut App| {
            let mut parts = app.world_mut().query::<(&Part, &Visibility)>();
            let center = parts.iter(app.world()).find(|(p, _)| matches!(p, Part::Center));
            *center.unwrap().1 != Visibility::Hidden
        };
        assert!(!visible(&mut app));
        press(&mut app, KeyCode::KeyC);
        assert!(visible(&mut app));
        press(&mut app, KeyCode::KeyC);
        assert!(!visible(&mut app));
    }

    #[test]
    fn a_click_on_a_generation_or_a_species_changes_the_creature() {
        let run = folder("click");
        write_as(&run, "c3", 0, 0.5, 95, "b");
        write(&run, "c1", 0, 1.0, 90);
        write(&run, "c2", 1, 2.0, 80);
        let mut app = app();
        app.insert_resource(Watch::new(&run).unwrap());
        app.update();
        let state = |app: &mut App| {
            let stages = app.world_mut().query::<&Stage>().iter(app.world()).count();
            let lists = app.world_mut().query::<&Generations>().iter(app.world()).count();
            assert_eq!((stages, lists), (1, 1), "the previous one must leave");
            app.world().resource::<CurrentReplay>().0.header.genome.id.clone()
        };
        assert_eq!(state(&mut app), "c2");
        cursor::<With<Control>>(&mut app, Some(Control::Generation(0)), 0.0);
        click(&mut app);
        assert_eq!(state(&mut app), "c1");
        press(&mut app, KeyCode::PageUp);
        assert_eq!(state(&mut app), "c2");
        press(&mut app, KeyCode::PageDown);
        assert_eq!(state(&mut app), "c1");
        press(&mut app, KeyCode::KeyL);
        assert_eq!(state(&mut app), "c2");
        assert!(app.world().resource::<Watch>().chosen.is_none());
        press(&mut app, KeyCode::PageDown);
        let other = app.world().resource::<Watch>().alike()[1].species;
        cursor::<With<Control>>(&mut app, Some(Control::Species(0, other)), 0.0);
        click(&mut app);
        assert_eq!(state(&mut app), "c3");
        press(&mut app, KeyCode::KeyS);
        assert_eq!(state(&mut app), "c1");
    }

    #[test]
    fn a_click_in_the_family_tree_changes_the_creature() {
        let run = folder("tree");
        write(&run, "c1", 0, 1.0, 90);
        write(&run, "c2", 1, 2.0, 80);
        write_archive(
            &run,
            &[("c0", None, 0, 0.2), ("c1", None, 0, 1.0), ("c2", Some("c1"), 1, 2.0)],
        );
        let mut app = app();
        app.insert_resource(Watch::new(&run).unwrap());
        app.world_mut().spawn(Window::default());
        app.update();
        let state = |app: &mut App| {
            let covers = app.world_mut().query::<&tree::Overlay>().iter(app.world()).count();
            let creature = app.world().resource::<CurrentReplay>().0.header.genome.id.clone();
            (covers, creature)
        };
        let press_and_release = |app: &mut App, creature: usize| {
            let at = app.world().resource::<Tree>().place(creature);
            let mut windows = app.world_mut().query::<&mut Window>();
            let mut window = windows.single_mut(app.world_mut()).unwrap();
            window.set_cursor_position(Some(at));
            app.update();
            click(app);
            app.world_mut().resource_mut::<ButtonInput<MouseButton>>().release(MouseButton::Left);
            app.update();
            app.world_mut().resource_mut::<ButtonInput<MouseButton>>().clear();
        };
        assert_eq!(state(&mut app), (0, "c2".into()));
        cursor::<With<Control>>(&mut app, Some(Control::Tree), 0.0);
        click(&mut app);
        assert_eq!(state(&mut app), (1, "c2".into()));
        // It was not filmed, so the tree stays.
        press_and_release(&mut app, 0);
        assert_eq!(state(&mut app), (1, "c2".into()));
        press_and_release(&mut app, 1);
        app.update();
        assert_eq!(state(&mut app), (0, "c1".into()));
        press(&mut app, KeyCode::KeyT);
        assert_eq!(state(&mut app).0, 1);
        press(&mut app, KeyCode::Escape);
        assert_eq!(state(&mut app).0, 0);
    }

    #[test]
    fn parts_are_counted_by_kind() {
        let sense = |kind: &str| Sense { kind: kind.into() };
        let genome = Genome {
            id: String::new(),
            parent: None,
            generation: 0,
            blocks: vec![Block { id: "a".into(), size: [0.1; 3] }],
            muscles: vec![Muscle { force: 300.0 }, Muscle { force: 70.2 }],
            senses: vec![sense("eye"), sense("touch"), sense("eye")],
        };
        assert_eq!(describe(&genome), ["1 block", "2 eyes", "touch x1", "2 muscles, 70 to 300 N"]);
    }
}
