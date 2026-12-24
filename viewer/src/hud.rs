//! Panels over the 3D view: who the creature is, how it is doing, and the playback bar.

use bevy::{prelude::*, ui::RelativeCursorPosition};

use crate::{
    playback::Playback,
    replay::{Organ, Pose},
    scene::{CurrentReplay, Orbiting, Part, Shown, View, muscle_color},
};

const INK: Color = Color::srgb(0.13, 0.15, 0.19);
const FAINT: Color = Color::srgb(0.42, 0.45, 0.51);
const PANEL: Color = Color::srgba(1.0, 1.0, 1.0, 0.86);
const TRACK: Color = Color::srgb(0.84, 0.86, 0.89);
const ACCENT: Color = Color::srgb(0.22, 0.42, 0.80);
const HELP: &str = "Space play    Left/Right frame    Up/Down speed    Home restart    \
                    F follow    C center of mass    Drag orbit    Wheel zoom";

/// Text that changes during playback.
#[derive(Component, Clone, Copy, PartialEq)]
pub enum Live {
    Distance,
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
}

#[derive(Component)]
pub struct MuscleDot(usize);

/// Clickable parts of the playback bar.
#[derive(Component, Clone, Copy, PartialEq)]
pub enum Control {
    Play,
    Timeline,
}

/// Areas where dragging must not turn the camera.
#[derive(Component)]
pub struct Panel;

fn text(content: impl Into<String>, size: f32, color: Color) -> impl Bundle {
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
    let radius = BorderRadius::all(px(height / 2.0));
    parent
        .spawn((
            Node { width: percent(100), height: px(height), border_radius: radius, ..default() },
            BackgroundColor(TRACK),
        ))
        .with_children(|track| {
            track.spawn((
                bar,
                Node {
                    width: percent(0),
                    height: percent(100),
                    border_radius: radius,
                    ..default()
                },
                BackgroundColor(ACCENT),
            ));
        });
}

/// Organs of the same kind together, in the order the body lists them: large bodies have dozens.
fn by_kind(organs: &[Organ]) -> Vec<(&str, Vec<&Organ>)> {
    let mut kinds: Vec<(&str, Vec<&Organ>)> = Vec::new();
    for organ in organs {
        match kinds.iter_mut().find(|(kind, _)| *kind == organ.kind) {
            Some((_, others)) => others.push(organ),
            None => kinds.push((&organ.kind, vec![organ])),
        }
    }
    kinds
}

fn describe(kind: &str, organs: &[&Organ]) -> String {
    let count = if organs.len() > 1 { format!(" x{}", organs.len()) } else { String::new() };
    let forces = || organs.iter().filter_map(|o| o.force);
    let (weakest, strongest) = (forces().fold(f32::MAX, f32::min), forces().fold(0.0, f32::max));
    match strongest {
        0.0 => format!("{kind}{count}"),
        _ if weakest.round() == strongest.round() => format!("{kind}{count}, {strongest:.0} N"),
        _ => format!("{kind}{count}, {weakest:.0} to {strongest:.0} N"),
    }
}

pub fn spawn(mut commands: Commands, replay: Res<CurrentReplay>) {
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
    commands.spawn(panel(card)).with_children(|card| {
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
        line(&format!("Score, median of {}", score.runs), format!("{:.2} m", score.distance), None);
        line("Weight", format!("{:.2} kg", header.mass), None);
        line("Distance", String::new(), Some(Live::Distance));
        line("Speed", String::new(), Some(Live::Speed));
        if replay.0.course.is_some() {
            line("Ground", String::new(), Some(Live::Ground));
        }
        line("Energy", String::new(), Some(Live::Energy));
        gauge(card, Bar::Energy, 6.0);

        card.spawn((
            text(
                format!("Segments: {}, organs: {}", genome.segments.len(), genome.organs.len()),
                13.0,
                FAINT,
            ),
            Node { margin: UiRect::top(px(8)), ..default() },
        ));
        for (kind, organs) in by_kind(&genome.organs) {
            card.spawn(text(describe(kind, &organs), 13.0, INK));
            if kind == "muscle" {
                let dots = Node {
                    flex_wrap: FlexWrap::Wrap,
                    column_gap: px(6),
                    row_gap: px(6),
                    ..default()
                };
                card.spawn(dots).with_children(|r| {
                    for muscle in 0..organs.len() {
                        r.spawn((
                            Node {
                                width: px(10),
                                height: px(10),
                                border_radius: BorderRadius::MAX,
                                ..default()
                            },
                            BackgroundColor(TRACK),
                            MuscleDot(muscle),
                        ));
                    }
                });
            }
        }
    });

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
                .with_children(|t| gauge(t, Bar::Timeline, 8.0));
                r.spawn((Live::Clock, text("", 14.0, INK)));
            });
        bar.spawn(row()).with_children(|r| {
            r.spawn(text(HELP, 12.0, FAINT));
            r.spawn((Live::Follow, text("", 12.0, FAINT)));
        });
    });
}

pub fn keyboard(
    keys: Res<ButtonInput<KeyCode>>,
    mut playback: ResMut<Playback>,
    mut view: Single<&mut View>,
    mut marks: Query<(&Part, &mut Visibility)>,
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
            KeyCode::KeyC => {
                for (part, mut visibility) in &mut marks {
                    if matches!(part, Part::Center | Part::Plumb) {
                        visibility.toggle_inherited_hidden();
                    }
                }
            }
            _ => {}
        }
    }
}

pub fn mouse(
    buttons: Res<ButtonInput<MouseButton>>,
    controls: Query<(&Control, &RelativeCursorPosition)>,
    panels: Query<&RelativeCursorPosition, With<Panel>>,
    mut playback: ResMut<Playback>,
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
            Live::Speed => {
                format!("{:.2} m/s", speed(&replay.pose(playback.position - 50.0), pose, &playback))
            }
            Live::Energy => format!("{:.0} of {:.0} J", pose.energy.max(0.0), replay.header.energy),
            Live::Ground => {
                replay.course.as_ref().map_or("", |c| c.kind(pose.center.x)).to_string()
            }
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
        };
        node.width = percent(100.0 * share.clamp(0.0, 1.0));
    }
    for (dot, mut color) in &mut dots {
        color.0 = muscle_color(pose.activations[dot.0]);
    }
}

/// Mean forward speed over the last second, since the raw one jumps at every stroke.
fn speed(before: &Pose, now: &Pose, playback: &Playback) -> f32 {
    let seconds = playback.seconds().min(1.0) as f32;
    if seconds > 0.0 { (now.center.x - before.center.x) / seconds } else { 0.0 }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{replay::tests::sample, scene};

    /// The real panels and controls, without a window. The sample run has two frames.
    fn app() -> App {
        let replay = sample();
        let mut app = App::new();
        app.add_plugins(MinimalPlugins)
            .init_resource::<Assets<Mesh>>()
            .init_resource::<Assets<StandardMaterial>>()
            .init_resource::<ButtonInput<KeyCode>>()
            .init_resource::<ButtonInput<MouseButton>>()
            .init_resource::<Orbiting>()
            .insert_resource(Shown(replay.pose(0.0)))
            .insert_resource(Playback::new(100, 50.0))
            .insert_resource(CurrentReplay(replay))
            .add_systems(Startup, (scene::spawn_creature, spawn))
            .add_systems(Update, (keyboard, mouse, scene::show_pose, update).chain());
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
        app.world_mut().resource_mut::<ButtonInput<MouseButton>>().press(MouseButton::Left);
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
    fn organs_are_listed_by_kind() {
        let organ = |kind: &str, force| Organ { id: String::new(), kind: kind.into(), force };
        let organs = [
            organ("muscle", Some(300.0)),
            organ("brain", None),
            organ("muscle", Some(70.2)),
            organ("brain", None),
            organ("reserve", None),
        ];
        let lines: Vec<String> = by_kind(&organs).iter().map(|(k, o)| describe(k, o)).collect();
        assert_eq!(lines, ["muscle x2, 70 to 300 N", "brain x2", "reserve"]);
        assert_eq!(describe("muscle", &[&organs[0]]), "muscle, 300 N");
    }
}
