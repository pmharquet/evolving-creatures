//! The family tree of a run: every creature ever born, from left to right in order of birth.
//! It is read from the archive of the run, so it shows finished runs and grows with live ones.

use std::{
    collections::{HashMap, HashSet},
    fs,
    path::{Path, PathBuf},
    time::{Duration, SystemTime},
};

use bevy::{
    asset::RenderAssetUsages,
    input::mouse::{AccumulatedMouseScroll, MouseScrollUnit},
    prelude::*,
    render::render_resource::{Extent3d, TextureDimension, TextureFormat},
};
use rusqlite::{Connection, OpenFlags};

use crate::{
    hud::{ACCENT, FAINT, INK, PANEL, text},
    live::Watch,
    replay::{Genome, Unit},
    scene::CurrentReplay,
};

type Ink = [u8; 3];
const PAPER: Ink = [252, 252, 253];
const RULE: Ink = [232, 234, 238];
const NEAR: Ink = [203, 208, 216]; // of a creature that goes nowhere
const FAR: Ink = [24, 84, 190]; // of the one that goes furthest
const LINE: Ink = [215, 45, 45];
// Around the tree, in logical pixels: room for the title and for the legend.
const MARGIN: (Vec2, Vec2) = (Vec2::new(40.0, 96.0), Vec2::new(40.0, 56.0));
// Above and below, where a tree seen up close must not run into the words.
const BANDS: (f32, f32) = (90.0, 44.0);
const REACH: f32 = 12.0; // how close to a creature the pointer must be
const CLOSEST: f32 = 40.0;

#[derive(Debug, Clone, PartialEq)]
struct Birth {
    id: String,
    parent: Option<usize>,
    generation: u32,
    score: f32,
    alive: bool,
    blocks: Vec<String>,
    muscles: usize,
    changes: Vec<String>,
}

/// Every creature of a run, oldest first.
fn read(archive: &Path) -> rusqlite::Result<Vec<Birth>> {
    let db = Connection::open_with_flags(archive, OpenFlags::SQLITE_OPEN_READ_ONLY)?;
    // Evolution may be writing: better to try again at the next picture than to freeze this one.
    db.busy_timeout(Duration::from_millis(20))?;
    let mut query =
        db.prepare("SELECT genome, score, alive, mutations FROM creatures ORDER BY number")?;
    let mut rows = query.query([])?;
    let (mut births, mut known) = (Vec::new(), HashMap::new());
    while let Some(row) = rows.next()? {
        let Ok(genome) = serde_json::from_str::<Genome>(row.get_ref(0)?.as_str()?) else {
            continue;
        };
        let mut blocks: Vec<_> = genome.blocks.into_iter().map(|b| b.id).collect();
        blocks.sort();
        known.insert(genome.id.clone(), births.len());
        births.push(Birth {
            id: genome.id,
            parent: genome.parent.and_then(|parent| known.get(&parent).copied()),
            generation: genome.generation,
            score: row.get::<_, Option<f32>>(1)?.unwrap_or(0.0),
            alive: row.get(2)?,
            blocks,
            muscles: genome.muscles.len(),
            changes: serde_json::from_str(row.get_ref(3)?.as_str()?).unwrap_or_default(),
        });
    }
    Ok(births)
}

#[derive(Resource)]
pub struct Tree {
    pub open: bool,
    births: Vec<Birth>,
    /// The height of each creature, counted in rows from the top.
    rows: Vec<usize>,
    /// The archive that was read, and when it had been written.
    source: Option<(PathBuf, SystemTime)>,
    window: Vec2, // logical pixels
    density: f32, // physical pixels in a logical one
    zoom: f32,
    shift: Vec2,
    pointed: Option<usize>,
}

impl Default for Tree {
    fn default() -> Self {
        Self {
            open: false,
            births: Vec::new(),
            rows: Vec::new(),
            source: None,
            window: Vec2::new(1280.0, 760.0),
            density: 1.0,
            zoom: 1.0,
            shift: Vec2::ZERO,
            pointed: None,
        }
    }
}

impl Tree {
    pub fn new(open: bool) -> Self {
        Self { open, ..default() }
    }

    fn plant(&mut self, births: Vec<Birth>) {
        self.rows = rows(&births);
        self.births = births;
        self.pointed = None;
    }

    /// A creature and all its ancestors.
    fn line(&self, creature: usize) -> Vec<usize> {
        line(&self.births, creature)
    }

    fn room(&self) -> Vec2 {
        (self.window - MARGIN.0 - MARGIN.1).max(Vec2::ONE)
    }

    /// Where a creature is in the window.
    pub fn place(&self, creature: usize) -> Vec2 {
        let last = self.births.len().saturating_sub(1).max(1) as f32;
        let height = self.rows.iter().max().map_or(1, |row| row + 1) as f32;
        let at = Vec2::new(creature as f32 / last, (self.rows[creature] as f32 + 0.5) / height);
        MARGIN.0 + self.shift + at * self.room() * self.zoom
    }

    fn nearest(&self, pointer: Vec2) -> Option<usize> {
        if pointer.y < BANDS.0 || pointer.y > self.window.y - BANDS.1 {
            return None;
        }
        let near = |i: &usize| self.place(*i).distance_squared(pointer);
        let found = (0..self.births.len()).min_by(|a, b| near(a).total_cmp(&near(b)))?;
        (near(&found) < REACH * REACH).then_some(found)
    }

    /// What is under the pointer stays under it. The tree never leaves the window.
    fn zoom_at(&mut self, pointer: Vec2, by: f32) {
        let zoom = (self.zoom * by).clamp(1.0, CLOSEST);
        let from = pointer - MARGIN.0;
        let shift = from - (from - self.shift) * (zoom / self.zoom);
        self.zoom = zoom;
        self.drag(shift - self.shift);
    }

    fn drag(&mut self, by: Vec2) {
        self.shift = (self.shift + by).clamp(self.room() * (1.0 - self.zoom), Vec2::ZERO);
    }

    /// The first creature of each generation.
    fn generations(&self) -> Vec<usize> {
        let starts =
            |i: &usize| *i == 0 || self.births[*i].generation != self.births[*i - 1].generation;
        (0..self.births.len()).filter(starts).collect()
    }

    fn summary(&self) -> String {
        let founders = self.births.iter().filter(|b| b.parent.is_none()).count();
        let had_children: HashSet<_> = self.births.iter().filter_map(|b| b.parent).collect();
        let lucky = had_children.iter().filter(|&&i| self.births[i].parent.is_none()).count();
        let living = (0..self.births.len()).filter(|&i| self.births[i].alive);
        let families: HashSet<_> = living.filter_map(|i| self.line(i).last().copied()).collect();
        let families = match families.len() {
            1 => "1 family alive".into(),
            n => format!("{n} families alive"),
        };
        format!(
            "{} creatures    {founders} founders, {lucky} had children    {families}",
            self.births.len()
        )
    }

    /// The whole tree, with one line of descent in red.
    fn paint(&self, line: &[usize]) -> Canvas {
        let mut canvas = Canvas::new((self.window * self.density).as_uvec2().max(UVec2::ONE));
        let place = |i| self.place(i) * self.density;
        let thin = self.density.max(1.0);
        for first in self.generations() {
            let x = place(first).x - 5.0 * self.density;
            canvas.bar(Vec2::new(x, 0.0), Vec2::new(x, canvas.size.y), thin, RULE);
        }
        let furthest = self.births.iter().map(|b| b.score).fold(0.1, f32::max);
        let on_line: HashSet<_> = line.iter().copied().collect();
        // The line comes last, over all others.
        for red in [false, true] {
            for (i, birth) in self.births.iter().enumerate() {
                if on_line.contains(&i) != red {
                    continue;
                }
                let share = (birth.score / furthest).clamp(0.0, 1.0);
                let ink = if red { LINE } else { mix(NEAR, FAR, share) };
                let at = place(i);
                if let Some(parent) = birth.parent {
                    let from = place(parent);
                    let width = if red { 3.0 * thin } else { thin };
                    canvas.bar(from, Vec2::new(from.x, at.y), width, ink);
                    canvas.bar(Vec2::new(from.x, at.y), at, width, ink);
                }
                let radius = if red { 4.5 } else { 1.5 + 2.0 * share };
                let radius = radius * self.zoom.powf(0.3) * self.density;
                canvas.dot(at, radius, ink);
                if birth.parent.is_some_and(|p| self.births[p].blocks != birth.blocks) {
                    canvas.dot(at, 0.55 * radius, PAPER);
                }
            }
        }
        let size = canvas.size;
        canvas.fill(Vec2::ZERO, Vec2::new(size.x, BANDS.0 * self.density), PAPER);
        canvas.fill(Vec2::new(0.0, size.y - BANDS.1 * self.density), size, PAPER);
        canvas
    }
}

fn line(births: &[Birth], creature: usize) -> Vec<usize> {
    std::iter::successors(Some(creature), |&i| births[i].parent).collect()
}

/// One row for each line of descent. A child goes on along the row of its parent, the others
/// fork below. The best creature of all goes on along the first row, then the largest families.
fn rows(births: &[Birth]) -> Vec<usize> {
    let mut children = vec![Vec::new(); births.len()];
    let mut descendants = vec![1; births.len()];
    for (i, birth) in births.iter().enumerate().rev() {
        if let Some(parent) = birth.parent {
            children[parent].push(i);
            descendants[parent] += descendants[i];
        }
    }
    let best = (0..births.len()).max_by(|&a, &b| births[a].score.total_cmp(&births[b].score));
    let first: HashSet<_> = best.map(|best| line(births, best)).into_iter().flatten().collect();
    let rank = |i: &usize| (first.contains(i), descendants[*i]);

    let (mut rows, mut next) = (vec![0; births.len()], 0);
    let mut waiting: Vec<_> = (0..births.len()).filter(|&i| births[i].parent.is_none()).collect();
    waiting.sort_by_key(rank);
    let mut waiting: Vec<_> = waiting.into_iter().map(|founder| (founder, None)).collect();
    while let Some((creature, row)) = waiting.pop() {
        rows[creature] = row.unwrap_or_else(|| {
            next += 1;
            next - 1
        });
        let mut born = std::mem::take(&mut children[creature]);
        born.sort_by_key(rank);
        let heir = born.pop();
        waiting.extend(born.into_iter().map(|child| (child, None)));
        waiting.extend(heir.map(|child| (child, Some(rows[creature]))));
    }
    rows
}

fn mix(from: Ink, to: Ink, share: f32) -> Ink {
    std::array::from_fn(|i| {
        (f32::from(from[i]) + (f32::from(to[i]) - f32::from(from[i])) * share).round() as u8
    })
}

/// A picture in memory: thousands of creatures would be too many interface elements.
struct Canvas {
    size: Vec2,
    width: usize,
    pixels: Vec<u8>,
}

impl Canvas {
    fn new(size: UVec2) -> Self {
        let [r, g, b] = PAPER;
        let pixels = [r, g, b, 255].repeat((size.x * size.y) as usize);
        Self { size: size.as_vec2(), width: size.x as usize, pixels }
    }

    fn blend(&mut self, x: usize, y: usize, ink: Ink, share: f32) {
        let at = 4 * (y * self.width + x);
        let under = [self.pixels[at], self.pixels[at + 1], self.pixels[at + 2]];
        self.pixels[at..at + 3].copy_from_slice(&mix(under, ink, share));
    }

    /// The pixels between two corners, without those outside of the picture.
    fn inside(&self, low: Vec2, high: Vec2) -> impl Iterator<Item = (usize, usize)> + use<> {
        let low = low.clamp(Vec2::ZERO, self.size).as_uvec2();
        let high = high.clamp(Vec2::ZERO, self.size).as_uvec2();
        (low.y..high.y).flat_map(move |y| (low.x..high.x).map(move |x| (x as usize, y as usize)))
    }

    /// Upright or level.
    fn bar(&mut self, from: Vec2, to: Vec2, width: f32, ink: Ink) {
        let half = Vec2::splat(width / 2.0);
        let low = (from.min(to) - half).round();
        let high = (from.max(to) + half).round().max(low + Vec2::ONE);
        self.fill(low, high, ink);
    }

    fn fill(&mut self, low: Vec2, high: Vec2, ink: Ink) {
        for (x, y) in self.inside(low, high) {
            self.blend(x, y, ink, 1.0);
        }
    }

    fn dot(&mut self, center: Vec2, radius: f32, ink: Ink) {
        let reach = Vec2::splat(radius + 1.0);
        for (x, y) in self.inside(center - reach, center + reach + Vec2::ONE) {
            let away = center.distance(Vec2::new(x as f32 + 0.5, y as f32 + 0.5));
            self.blend(x, y, ink, (radius + 0.5 - away).clamp(0.0, 1.0));
        }
    }

    fn image(self) -> Image {
        let extent = Extent3d { width: self.width as u32, height: self.size.y as u32, ..default() };
        let format = TextureFormat::Rgba8UnormSrgb;
        let usages = RenderAssetUsages::RENDER_WORLD;
        Image::new(extent, TextureDimension::D2, self.pixels, format, usages)
    }
}

pub fn open(tree: Res<Tree>) -> bool {
    tree.open
}

/// Keys, wheel and pointer. A click puts a creature on stage, if it was filmed.
#[expect(clippy::too_many_arguments)]
pub fn control(
    keys: Res<ButtonInput<KeyCode>>,
    buttons: Res<ButtonInput<MouseButton>>,
    scroll: Res<AccumulatedMouseScroll>,
    windows: Query<&Window>,
    mut watch: Option<ResMut<Watch>>,
    mut tree: ResMut<Tree>,
    mut before: Local<Vec2>,
    mut dragged: Local<Option<f32>>, // how far, since the button went down
) {
    let Some(watch) = &mut watch else { return };
    if keys.just_pressed(KeyCode::KeyT) || (tree.open && keys.just_pressed(KeyCode::Escape)) {
        tree.open = !tree.open;
    }
    let Ok(window) = windows.single() else { return };
    if !tree.open {
        *dragged = None;
        return;
    }
    if (tree.window, tree.density) != (window.size(), window.scale_factor()) {
        (tree.window, tree.density) = (window.size(), window.scale_factor());
        tree.drag(Vec2::ZERO);
    }
    let Some(pointer) = window.cursor_position() else { return };
    let moved = pointer - std::mem::replace(&mut *before, pointer);
    if scroll.delta.y != 0.0 {
        let notches = match scroll.unit {
            MouseScrollUnit::Line => scroll.delta.y,
            MouseScrollUnit::Pixel => scroll.delta.y / 100.0,
        };
        tree.zoom_at(pointer, (0.25 * notches).exp());
    }
    if buttons.just_pressed(MouseButton::Left) {
        *dragged = Some(0.0);
    } else if let Some(far) = &mut *dragged
        && moved != Vec2::ZERO
    {
        *far += moved.length();
        tree.drag(moved);
    }
    let pointed = tree.nearest(pointer);
    if pointed != tree.pointed {
        tree.pointed = pointed;
    }
    if buttons.just_released(MouseButton::Left)
        && dragged.take().is_some_and(|far| far < 5.0)
        && let Some(creature) = pointed
        && watch.show(&tree.births[creature].id)
    {
        tree.open = false;
    }
}

/// Reads the archive when the tree opens, then after each birth.
pub fn grow(watch: Option<Res<Watch>>, mut tree: ResMut<Tree>) {
    let Some(archive) = watch.and_then(|w| Some(w.run()?.join("archive.db"))) else { return };
    let Ok(written) = fs::metadata(&archive).and_then(|m| m.modified()) else { return };
    let source = Some((archive, written));
    if tree.source == source {
        return;
    }
    if let Some(births) = source.as_ref().and_then(|(archive, _)| read(archive).ok()) {
        tree.plant(births);
        tree.source = source;
    }
}

#[derive(Component)]
pub struct Overlay;

/// Covers the window with the tree. Drawn again at every change.
pub fn draw(
    mut commands: Commands,
    tree: Res<Tree>,
    watch: Option<Res<Watch>>,
    replay: Res<CurrentReplay>,
    mut images: ResMut<Assets<Image>>,
    old: Query<Entity, With<Overlay>>,
) {
    if !(tree.is_changed() || (tree.open && replay.is_changed())) {
        return;
    }
    for entity in &old {
        commands.entity(entity).despawn();
    }
    let Some(watch) = watch.filter(|_| tree.open) else { return };

    let on_stage = &replay.0.header.genome.id;
    let on_stage = tree.births.iter().position(|birth| birth.id == *on_stage);
    let line = tree.pointed.or(on_stage).map(|i| tree.line(i)).unwrap_or_default();
    let at = |left: f32, top: f32| Node {
        position_type: PositionType::Absolute,
        left: px(left),
        top: px(top),
        ..default()
    };
    let cover = Node { width: percent(100), height: percent(100), ..at(0.0, 0.0) };
    let picture = ImageNode::new(images.add(tree.paint(&line).image()));
    commands.spawn((Overlay, GlobalZIndex(1), cover.clone())).with_children(|page| {
        page.spawn((picture, cover));
        page.spawn((text(watch.name(), 22.0, INK), at(40.0, 14.0)));
        let summary = if tree.births.is_empty() {
            "No archive in this folder".into()
        } else {
            tree.summary()
        };
        page.spawn((text(summary, 13.0, FAINT), at(40.0, 44.0)));
        let mut free = 0.0;
        for first in tree.generations() {
            let left = tree.place(first).x;
            // Labels that would overlap are left out.
            if left >= free && left < tree.window.x {
                let label = format!("Gen {}", tree.births[first].generation);
                page.spawn((text(label, 13.0, FAINT), at(left, 72.0)));
                free = left + 52.0;
            }
        }
        let bottom = tree.window.y - 34.0;
        if let Some(last) = line.first() {
            let legend = format!(
                "Red: {} and its {} ancestors    Dark: goes far    Ring: gained or lost a block",
                tree.births[*last].id,
                line.len() - 1
            );
            page.spawn((text(legend, 12.0, FAINT), at(40.0, bottom)));
        }
        let help = "Click watch    Wheel zoom    Drag move    T close";
        let right = Node { right: px(40), left: auto(), ..at(0.0, bottom) };
        page.spawn((text(help, 12.0, FAINT), right));
        if let Some(creature) = tree.pointed {
            let filmed = watch.film(&tree.births[creature].id).is_some();
            tell(page, &tree, creature, filmed, watch.unit());
        }
    });
}

/// Who is under the pointer.
fn tell(page: &mut ChildSpawnerCommands, tree: &Tree, creature: usize, filmed: bool, unit: Unit) {
    let birth = &tree.births[creature];
    let card = Vec2::new(230.0, 124.0);
    let at = tree.place(creature);
    // Beside the creature, on the side that has room.
    let left =
        if at.x + card.x + 32.0 > tree.window.x { at.x - card.x - 16.0 } else { at.x + 16.0 };
    let top = (at.y - card.y / 2.0).clamp(8.0, (tree.window.y - card.y - 8.0).max(8.0));
    let node = Node {
        position_type: PositionType::Absolute,
        left: px(left),
        top: px(top),
        width: px(card.x),
        padding: UiRect::all(px(12)),
        flex_direction: FlexDirection::Column,
        row_gap: px(4),
        border: UiRect::all(px(1)),
        border_radius: BorderRadius::all(px(8)),
        ..default()
    };
    let edge = BorderColor::all(FAINT.with_alpha(0.3));
    page.spawn((node, BackgroundColor(PANEL.with_alpha(0.97)), edge)).with_children(|card| {
        card.spawn(text(format!("{}    {}", birth.id, unit.write(birth.score)), 16.0, INK));
        let origin = match birth.parent {
            Some(parent) => {
                format!("generation {}, child of {}", birth.generation, tree.births[parent].id)
            }
            None => "founder".into(),
        };
        card.spawn(text(origin, 12.0, FAINT));
        let body = format!("{} blocks, {} muscles", birth.blocks.len(), birth.muscles);
        card.spawn(text(body, 12.0, INK));
        if !birth.changes.is_empty() {
            card.spawn(text(birth.changes.join(", ").replace('_', " "), 12.0, INK));
        }
        let (hint, ink) = if filmed { ("Click to watch", ACCENT) } else { ("Not filmed", FAINT) };
        card.spawn(text(hint, 12.0, ink));
    });
}

#[cfg(test)]
pub mod tests {
    use bevy::ecs::system::RunSystemOnce;

    use super::*;
    use crate::live::tests::{folder, write};

    fn birth(id: &str, parent: Option<usize>, generation: u32, score: f32) -> Birth {
        Birth {
            id: id.into(),
            parent,
            generation,
            score,
            alive: false,
            blocks: vec!["a".into()],
            muscles: 0,
            changes: Vec::new(),
        }
    }

    /// Two founders. The second has two children; the best is a grandchild, by the lesser one.
    fn family() -> Vec<Birth> {
        vec![
            birth("c0", None, 0, 0.1),
            birth("c1", None, 0, 1.0),
            birth("c2", Some(1), 1, 2.0),
            birth("c3", Some(1), 1, 1.5),
            birth("c4", Some(2), 1, 2.1),
            birth("c5", Some(2), 2, 1.9),
            birth("c6", Some(3), 2, 3.0),
        ]
    }

    fn tree() -> Tree {
        let mut tree = Tree::new(true);
        tree.plant(family());
        tree
    }

    /// As evolution writes it.
    pub fn write_archive(run: &Path, births: &[(&str, Option<&str>, u32, f32)]) {
        fs::create_dir_all(run).unwrap();
        let db = Connection::open(run.join("archive.db")).unwrap();
        db.execute_batch(
            "CREATE TABLE IF NOT EXISTS creatures (number INTEGER PRIMARY KEY, id TEXT,
             parent TEXT, generation INTEGER, alive INTEGER, score REAL, mutations TEXT,
             genome TEXT, details TEXT); DELETE FROM creatures;",
        )
        .unwrap();
        for (number, (id, parent, generation, score)) in (0i64..).zip(births) {
            let genome = serde_json::json!({
                "id": id, "parent": parent, "generation": generation,
                "blocks": [{"id": "a", "size": [0.1, 0.1, 0.1]}], "muscles": [], "senses": [],
            });
            let row =
                (number, id, parent, generation, true, score, "[\"tune\"]", genome.to_string());
            db.execute("INSERT INTO creatures VALUES (?, ?, ?, ?, ?, ?, ?, ?, '{}')", row).unwrap();
        }
    }

    #[test]
    fn the_archive_gives_every_creature_and_its_parent() {
        let run = folder("archive");
        write_archive(&run, &[("c0", None, 0, 0.5), ("c1", Some("c0"), 1, 1.5)]);
        let births = read(&run.join("archive.db")).unwrap();
        let mut child = birth("c1", Some(0), 1, 1.5);
        (child.alive, child.changes) = (true, vec!["tune".into()]);
        assert_eq!((births.len(), &births[1]), (2, &child));
        assert!(read(&run.join("missing.db")).is_err());
    }

    #[test]
    fn the_tree_grows_with_the_run() {
        let run = folder("grow");
        write(&run, "c0", 0, 0.5, 10);
        write_archive(&run, &[("c0", None, 0, 0.5)]);
        let mut world = World::new();
        world.insert_resource(Watch::new(&run).unwrap());
        world.insert_resource(Tree::new(true));
        world.run_system_once(grow).unwrap();
        assert_eq!(world.resource::<Tree>().births.len(), 1);
        write_archive(&run, &[("c0", None, 0, 0.5), ("c1", Some("c0"), 1, 1.5)]);
        world.run_system_once(grow).unwrap();
        assert_eq!(world.resource::<Tree>().births.len(), 2);
    }

    #[test]
    fn the_line_of_the_best_runs_along_the_first_row() {
        let births = family();
        let rows = rows(&births);
        let line = line(&births, 6);
        assert_eq!(line, [6, 3, 1]);
        assert!(line.iter().all(|&i| rows[i] == 0));
        // One row for each creature without children, and no two of them on the same.
        let mut ends = [0, 4, 5, 6].map(|i| rows[i]);
        ends.sort_unstable();
        assert_eq!(ends, [0, 1, 2, 3]);
        assert_eq!(rows[2], rows[5].min(rows[4]));
    }

    #[test]
    fn a_creature_is_found_where_it_is_drawn() {
        let mut tree = tree();
        for zoomed in [false, true] {
            if zoomed {
                tree.zoom_at(tree.place(4), 3.0);
            }
            assert_eq!(tree.nearest(tree.place(4)), Some(4));
            assert_eq!(tree.nearest(tree.place(4) + Vec2::splat(REACH)), None);
            let picture = tree.paint(&[4]);
            let at = tree.place(4).as_uvec2();
            let first = 4 * (at.y as usize * picture.width + at.x as usize);
            assert_eq!(picture.pixels[first..first + 3], LINE);
        }
    }

    #[test]
    fn zooming_keeps_what_is_under_the_pointer_and_the_tree_in_the_window() {
        let mut tree = tree();
        let before = tree.place(5);
        tree.zoom_at(before, 4.0);
        assert!(tree.place(5).distance(before) < 0.01);
        tree.drag(Vec2::splat(1e6));
        assert_eq!(tree.shift, Vec2::ZERO);
        tree.zoom_at(before, 0.01);
        assert_eq!((tree.zoom, tree.shift), (1.0, Vec2::ZERO));
        assert!(tree.place(5).distance(before) < 0.01);
    }

    #[test]
    fn an_empty_or_lonely_tree_can_be_drawn() {
        let mut tree = Tree::new(true);
        tree.paint(&[]);
        assert_eq!(tree.nearest(Vec2::ZERO), None);
        tree.plant(vec![birth("c0", None, 0, 0.0)]);
        tree.paint(&[0]);
        assert_eq!(tree.generations(), [0]);
    }

    #[test]
    fn families_are_counted_from_their_founders() {
        let mut births = family();
        births[4].alive = true;
        births[6].alive = true;
        let mut tree = Tree::new(true);
        tree.plant(births);
        assert_eq!(tree.summary(), "7 creatures    2 founders, 1 had children    1 family alive");
    }
}
