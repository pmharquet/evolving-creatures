//! Follows an evolution while it runs: finds the best creature of each generation and of each of
//! its species by itself, and puts the newest one on stage as soon as its replay is written.

use std::{
    collections::{BTreeMap, HashMap},
    fs,
    path::{Path, PathBuf},
    time::SystemTime,
};

use bevy::prelude::*;
use serde::Deserialize;

use crate::{
    playback::Playback,
    replay::{Replay, Unit},
    scene::{CurrentReplay, Shown},
};

const PAUSE: f32 = 1.0; // seconds between two looks at the folder
const SILENCE: u64 = 600; // seconds without a birth after which a run has stopped

/// The best creature of a species in one generation.
#[derive(Debug, Clone, PartialEq)]
pub struct Champion {
    pub generation: u32,
    pub id: String,
    pub score: f32,
    pub unit: Unit,
    /// Species are numbered in the order they appeared.
    pub species: usize,
    /// Inherited blocks: those who have the same ones are of one species.
    pub blocks: Vec<String>,
    file: PathBuf,
    written: SystemTime,
}

/// How far a run has got, in words.
#[derive(Debug, Clone, PartialEq)]
pub struct Progress {
    pub share: f32,
    pub generation: String,
    pub births: String,
    pub left: String,
}

/// The note that evolution leaves in the folder of the run after each birth.
#[derive(Deserialize)]
struct Note {
    born: u32,
    population: u32,
    generations: u32,
    /// Unknown until a first birth.
    seconds_left: Option<u64>,
}

impl Progress {
    /// None for a run made before notes, or if the note is being written.
    fn read(run: &Path) -> Option<Self> {
        let path = run.join("progress.json");
        let age = fs::metadata(&path).ok()?.modified().ok()?.elapsed().unwrap_or_default();
        let note = serde_json::from_slice(&fs::read(path).ok()?).ok()?;
        Self::new(&note, age.as_secs())
    }

    fn new(note: &Note, age: u64) -> Option<Self> {
        // Founders are generation 0.
        let all = note.population * (note.generations + 1);
        let (generation, born) =
            (note.born.checked_div(note.population)?, note.born.checked_rem(note.population)?);
        let finished = note.born >= all;
        let left = match note.seconds_left {
            _ if finished => "finished".into(),
            _ if age > SILENCE => "stopped".into(),
            None => String::new(),
            Some(seconds) => match seconds.saturating_sub(age).div_ceil(60).max(1) {
                minutes @ ..60 => format!("{minutes} min left"),
                minutes => format!("{} h {:02} left", minutes / 60, minutes % 60),
            },
        };
        let (generation, born) =
            if finished { (note.generations, note.population) } else { (generation, born) };
        Some(Self {
            share: (note.born as f32 / all as f32).min(1.0),
            generation: format!("Generation {generation} of {}", note.generations),
            births: format!("{born} of {} born", note.population),
            left,
        })
    }
}

/// The replays of the run being watched.
#[derive(Resource, Debug)]
pub struct Watch {
    /// Holds one run or many; the run with the newest replay is followed.
    root: PathBuf,
    folder: PathBuf,
    /// Files already read, so that each one is opened once. None: not a replay we can show.
    read: HashMap<PathBuf, (SystemTime, Option<Champion>)>,
    /// For each generation, oldest first, the best of each species, best first.
    pub generations: Vec<Vec<Champion>>,
    pub progress: Option<Progress>,
    /// The creature the user picked, which stays until they pick another. None follows the run.
    pub chosen: Option<Champion>,
    /// The blocks of the species to keep when changing generation; none for the best of all.
    species: Option<Vec<String>>,
    /// The file that is playing. Numbers of species may shift, a creature's file does not.
    on_stage: Option<(PathBuf, SystemTime)>,
    /// The user asked for another creature, so even a paused one must leave.
    asked: bool,
}

impl Watch {
    /// None as long as there is nothing to show.
    pub fn new(root: &Path) -> Option<Self> {
        let mut watch = Self {
            root: root.to_path_buf(),
            folder: PathBuf::new(),
            read: HashMap::new(),
            generations: Vec::new(),
            progress: None,
            chosen: None,
            species: None,
            on_stage: None,
            asked: false,
        };
        watch.look();
        (!watch.generations.is_empty()).then_some(watch)
    }

    /// Reads what is new in the folder. True if there is something new.
    fn look(&mut self) -> bool {
        let mut files = Vec::new();
        let before = self.folder.clone();
        // Someone looking at a creature stays in its run.
        let staying = self.chosen.is_some() && self.folder.is_dir();
        find_replays(if staying { &self.folder } else { &self.root }, &mut files);
        files.sort_by_key(|(written, _)| std::cmp::Reverse(*written));
        if !staying {
            let newest =
                files.iter().find(|(written, file)| self.champion(file, *written).is_some());
            let Some(folder) = newest.and_then(|(_, file)| file.parent()) else {
                return false;
            };
            self.folder = folder.to_path_buf();
        }
        files.retain(|(_, file)| file.parent() == Some(&self.folder));
        let mut found: Vec<Champion> =
            files.iter().filter_map(|(written, file)| self.champion(file, *written)).collect();
        // In the order of birth: names are numbered, so the shorter one comes first.
        found.sort_by_key(|c| (c.generation, c.id.len(), c.id.clone()));
        let mut species = HashMap::new();
        let mut best = BTreeMap::<(u32, usize), Champion>::new();
        for mut champion in found {
            let next = species.len() + 1;
            champion.species = *species.entry(champion.blocks.clone()).or_insert(next);
            let place = (champion.generation, champion.species);
            if best.get(&place).is_none_or(|b| b.score < champion.score) {
                best.insert(place, champion);
            }
        }
        let mut generations: Vec<Vec<Champion>> = Vec::new();
        for champion in best.into_values() {
            match generations.last_mut() {
                Some(alike) if alike[0].generation == champion.generation => alike.push(champion),
                _ => generations.push(vec![champion]),
            }
        }
        for generation in &mut generations {
            generation.sort_by(|a, b| b.score.total_cmp(&a.score));
        }

        let progress = self.run().and_then(Progress::read);
        let further = progress != self.progress && progress.is_some();
        if further || self.folder != before {
            self.progress = progress;
        }
        // An unreadable folder is no reason to clear the stage.
        let changed = !generations.is_empty() && generations != self.generations;
        if changed {
            self.generations = generations;
        }
        changed || further
    }

    fn champion(&mut self, file: &Path, written: SystemTime) -> Option<Champion> {
        if let Some((seen, champion)) = self.read.get(file)
            && *seen == written
        {
            return champion.clone();
        }
        let champion = Replay::header(file).ok().map(|header| {
            let unit = header.unit();
            let mut blocks: Vec<_> = header.genome.blocks.into_iter().map(|b| b.id).collect();
            blocks.sort();
            Champion {
                generation: header.genome.generation,
                id: header.genome.id,
                score: header.score.value,
                unit,
                species: 0,
                blocks,
                file: file.to_path_buf(),
                written,
            }
        });
        self.read.insert(file.to_path_buf(), (written, champion.clone()));
        champion
    }

    pub fn unit(&self) -> Unit {
        self.generations.last().map_or(Unit::Meters, |generation| generation[0].unit)
    }

    /// The best of each species in the generation to show.
    pub fn alike(&self) -> &[Champion] {
        let chosen = self.chosen.as_ref().map(|c| c.generation);
        let found = self.generations.iter().find(|g| Some(g[0].generation) == chosen);
        found.or(self.generations.last()).map_or(&[], |g| g)
    }

    /// The one that should be on stage.
    pub fn wanted(&self) -> Option<&Champion> {
        self.chosen.as_ref().or(self.alike().first())
    }

    /// Where the run is stored: replays of an evolution lie one folder deeper.
    pub fn run(&self) -> Option<&Path> {
        let deeper = self.folder.file_name().is_some_and(|name| name == "replays");
        if deeper { self.folder.parent() } else { Some(&self.folder) }
    }

    pub fn name(&self) -> String {
        self.run().and_then(Path::file_name).unwrap_or_default().to_string_lossy().into_owned()
    }

    /// Shows the best of the newest generation, whoever it becomes.
    pub fn follow_run(&mut self) {
        (self.chosen, self.species, self.asked) = (None, None, true);
    }

    /// Stays on the best creature of a generation, or of one of its species.
    pub fn pick(&mut self, generation: u32, species: Option<usize>) {
        let alike = self.generations.iter().flatten().filter(|c| c.generation == generation);
        let mut found = alike.filter(|c| species.is_none_or(|s| s == c.species));
        let Some(champion) = found.next().cloned() else { return };
        self.species = species.map(|_| champion.blocks.clone());
        (self.chosen, self.asked) = (Some(champion), true);
    }

    /// The replay of any creature of the run, if there is one.
    pub fn film(&self, id: &str) -> Option<&Champion> {
        self.read.get(&self.folder.join(format!("{id}.replay")))?.1.as_ref()
    }

    /// Stays on any creature of the run. False if it was not filmed.
    pub fn show(&mut self, id: &str) -> bool {
        let Some(mut creature) = self.film(id).cloned() else { return false };
        let alike = self.generations.iter().flatten().find(|c| c.blocks == creature.blocks);
        creature.species = alike.map_or(0, |c| c.species);
        self.species = Some(creature.blocks.clone());
        (self.chosen, self.asked) = (Some(creature), true);
        true
    }

    /// Moves through the generations, with the same species where it exists. Going past the
    /// newest follows the run again.
    pub fn turn(&mut self, forward: bool) {
        let Some(now) = self.wanted().map(|c| c.generation) else { return };
        let mut others = self.generations.iter();
        let next = if forward {
            others.find(|g| g[0].generation > now)
        } else {
            others.rfind(|g| g[0].generation < now)
        };
        let Some(next) = next else {
            if forward {
                self.follow_run();
            }
            return;
        };
        let same = next.iter().find(|c| self.species.as_ref() == Some(&c.blocks));
        (self.chosen, self.asked) = (Some(same.unwrap_or(&next[0]).clone()), true);
    }

    /// Goes to the next species of the same generation, from the best to the worst, then around.
    pub fn next_species(&mut self) {
        let Some(now) = self.wanted() else { return };
        let alike = self.alike();
        let place = alike.iter().position(|c| c.blocks == now.blocks).unwrap_or(0);
        let next = alike[(place + 1) % alike.len()].clone();
        self.species = Some(next.blocks.clone());
        (self.chosen, self.asked) = (Some(next), true);
    }

    /// The replay to put on stage, if it must change. An unreadable one is tried again later.
    fn next(&mut self, playing: bool) -> Option<Replay> {
        let wanted = self.wanted().map(|c| (c.file.clone(), c.written))?;
        if self.on_stage.as_ref() == Some(&wanted) {
            self.asked = false;
            return None;
        }
        // Pausing means looking closely: nothing leaves the stage by itself then.
        if !(playing || self.asked || self.on_stage.is_none()) {
            return None;
        }
        let replay = Replay::load(&wanted.0).ok()?;
        (self.on_stage, self.asked) = (Some(wanted), false);
        Some(replay)
    }

    /// The first replay, before the window opens.
    pub fn first(&mut self) -> Option<Replay> {
        self.next(true)
    }
}

fn find_replays(folder: &Path, found: &mut Vec<(SystemTime, PathBuf)>) {
    for entry in fs::read_dir(folder).into_iter().flatten().flatten() {
        let path = entry.path();
        if entry.file_type().is_ok_and(|kind| kind.is_dir()) {
            find_replays(&path, found);
        } else if path.extension().is_some_and(|e| e == "replay")
            && let Ok(written) = entry.metadata().and_then(|m| m.modified())
        {
            found.push((written, path));
        }
    }
}

pub fn title(replay: &Replay) -> String {
    format!("{} - evolving creatures", replay.header.genome.id)
}

/// Looks for new champions now and then, and changes the replay when another one is wanted.
pub fn follow(
    time: Res<Time>,
    watch: Option<ResMut<Watch>>,
    mut replay: ResMut<CurrentReplay>,
    mut shown: ResMut<Shown>,
    mut playback: ResMut<Playback>,
    mut windows: Query<&mut Window>,
    mut waited: Local<f32>,
) {
    let Some(mut watch) = watch else { return };
    *waited += time.delta_secs();
    let mut changed = false;
    if *waited >= PAUSE {
        *waited = 0.0;
        changed = watch.bypass_change_detection().look();
    }
    // At every look, or right after the user touched the list.
    let due = *waited == 0.0 || watch.is_changed();
    if due && let Some(next) = watch.bypass_change_detection().next(playback.playing) {
        for mut window in &mut windows {
            window.title = title(&next);
        }
        playback.restart(next.last_frame(), next.header.frame_rate);
        shown.0 = next.pose(0.0);
        replay.0 = next;
        changed = true;
    }
    if changed {
        watch.set_changed();
    }
}

#[cfg(test)]
pub mod tests {
    use super::*;
    use crate::replay::tests::bytes_of;

    /// A folder of its own for each test, emptied when it starts.
    pub fn folder(name: &str) -> PathBuf {
        let folder = std::env::temp_dir().join(format!("viewer-{}-{name}", std::process::id()));
        let _ = fs::remove_dir_all(&folder);
        fs::create_dir_all(&folder).unwrap();
        folder
    }

    /// Files written in the same instant would have no newest one.
    pub fn write(run: &Path, id: &str, generation: u32, score: f32, age: u64) {
        write_as(run, id, generation, score, age, "a");
    }

    /// A creature of the species that has only this block.
    pub fn write_as(run: &Path, id: &str, generation: u32, score: f32, age: u64, block: &str) {
        let folder = run.join("replays");
        fs::create_dir_all(&folder).unwrap();
        let path = folder.join(format!("{id}.replay"));
        fs::write(&path, bytes_of(id, generation, score, block)).unwrap();
        let time = SystemTime::now() - std::time::Duration::from_secs(age);
        fs::File::options().write(true).open(path).unwrap().set_modified(time).unwrap();
    }

    fn list(watch: &Watch) -> Vec<(u32, &str)> {
        watch.generations.iter().map(|g| (g[0].generation, g[0].id.as_str())).collect()
    }

    fn chosen(watch: &Watch) -> Option<u32> {
        watch.chosen.as_ref().map(|c| c.generation)
    }

    fn on_stage(watch: &mut Watch, playing: bool) -> Option<String> {
        watch.look();
        watch.next(playing).map(|replay| replay.header.genome.id)
    }

    #[test]
    fn the_best_of_each_generation_is_found() {
        let run = folder("best").join("hills");
        assert!(Watch::new(&run).is_none());
        write(&run, "c1", 0, 1.0, 90);
        write(&run, "c2", 0, 3.0, 80);
        write(&run, "c3", 1, 2.0, 70);
        fs::write(run.join("replays/c4.replay"), "an older version").unwrap();
        fs::write(run.join("replays/c5.replay.part"), bytes_of("c5", 1, 9.0, "a")).unwrap();
        let watch = Watch::new(&run).unwrap();
        assert_eq!(list(&watch), [(0, "c2"), (1, "c3")]);
        assert_eq!(watch.name(), "hills");
    }

    #[test]
    fn new_champions_come_on_stage_by_themselves() {
        let run = folder("live");
        write(&run, "c1", 0, 1.0, 90);
        let mut watch = Watch::new(&run).unwrap();
        assert_eq!(on_stage(&mut watch, true).unwrap(), "c1");
        assert!(on_stage(&mut watch, true).is_none());
        write(&run, "c2", 1, 0.5, 80);
        assert_eq!(on_stage(&mut watch, true).unwrap(), "c2");
        write(&run, "c3", 1, 2.0, 70);
        assert!(on_stage(&mut watch, false).is_none(), "paused");
        assert_eq!(on_stage(&mut watch, true).unwrap(), "c3");
    }

    #[test]
    fn a_chosen_generation_stays_until_the_user_leaves_it() {
        let root = folder("chosen");
        let (old, new) = (root.join("old"), root.join("new"));
        write(&old, "c1", 0, 1.0, 90);
        write(&old, "c2", 1, 2.0, 80);
        let mut watch = Watch::new(&root).unwrap();
        assert_eq!(on_stage(&mut watch, true).unwrap(), "c2");
        watch.turn(false);
        assert_eq!((chosen(&watch), on_stage(&mut watch, false).unwrap()), (Some(0), "c1".into()));
        watch.turn(false);
        assert_eq!(chosen(&watch), Some(0));
        write(&new, "d1", 0, 5.0, 10);
        assert!(on_stage(&mut watch, true).is_none());
        watch.turn(true);
        watch.turn(true);
        assert_eq!((chosen(&watch), on_stage(&mut watch, true).unwrap()), (None, "d1".into()));
        assert_eq!(watch.name(), "new");
    }

    #[test]
    fn the_best_of_each_species_is_found_and_keeps_its_number() {
        let run = folder("species");
        write_as(&run, "c9", 0, 1.0, 90, "two legs");
        write_as(&run, "c10", 0, 3.0, 80, "a tail");
        write_as(&run, "c70", 1, 2.0, 70, "a tail");
        write_as(&run, "c71", 1, 4.0, 60, "a tail");
        write_as(&run, "c72", 1, 5.0, 50, "a neck");
        write_as(&run, "c73", 1, 0.5, 40, "two legs");
        let mut watch = Watch::new(&run).unwrap();
        let all = |watch: &Watch| -> Vec<(usize, String)> {
            watch.alike().iter().map(|c| (c.species, c.id.clone())).collect()
        };
        let expected = [(3, "c72".into()), (2, "c71".into()), (1, "c73".into())];
        assert_eq!(all(&watch), expected);
        watch.next_species();
        assert_eq!((chosen(&watch), on_stage(&mut watch, true).unwrap()), (Some(1), "c71".into()));
        watch.turn(false);
        assert_eq!(on_stage(&mut watch, true).unwrap(), "c10", "the same species, earlier");
        watch.next_species();
        watch.next_species();
        assert_eq!(watch.wanted().unwrap().id, "c10", "around the two species of that generation");
        watch.follow_run();
        assert_eq!(on_stage(&mut watch, true).unwrap(), "c72");
    }

    #[test]
    fn progress_is_told_in_words() {
        let told = |born, seconds_left, age| {
            let note = Note { born, population: 64, generations: 8, seconds_left };
            let p = Progress::new(&note, age).unwrap();
            [p.generation, p.births, p.left].join(", ")
        };
        assert_eq!(told(300, Some(5700), 60), "Generation 4 of 8, 44 of 64 born, 1 h 34 left");
        assert_eq!(told(320, Some(90), 60), "Generation 5 of 8, 0 of 64 born, 1 min left");
        assert_eq!(told(320, None, 5), "Generation 5 of 8, 0 of 64 born, ");
        assert_eq!(told(320, Some(5700), 900), "Generation 5 of 8, 0 of 64 born, stopped");
        assert_eq!(told(576, Some(0), 9000), "Generation 8 of 8, 64 of 64 born, finished");
    }

    #[test]
    fn the_note_of_a_run_is_read_as_it_changes() {
        let run = folder("note");
        write(&run, "c1", 0, 1.0, 90);
        let mut watch = Watch::new(&run).unwrap();
        assert!(watch.progress.is_none() && !watch.look());
        let note = |born: u32| {
            let note = format!(
                "{{\"born\": {born}, \"population\": 64, \"generations\": 1, \"seconds_left\": 50}}"
            );
            fs::write(run.join("progress.json"), note).unwrap();
        };
        note(32);
        assert!(watch.look() && watch.progress.as_ref().unwrap().share == 0.25);
        assert!(!watch.look());
        fs::write(run.join("progress.json"), "{\"bor").unwrap();
        assert!(!watch.look() && watch.progress.is_some(), "half a note changes nothing");
        note(33);
        assert!(watch.look());
    }

    #[test]
    fn nothing_changes_by_itself_once_a_species_is_chosen() {
        let run = folder("pinned");
        write_as(&run, "c70", 1, 3.0, 90, "a tail");
        write_as(&run, "c71", 1, 2.0, 80, "a neck");
        let mut watch = Watch::new(&run).unwrap();
        assert_eq!(on_stage(&mut watch, true).unwrap(), "c70");
        watch.next_species();
        assert_eq!(on_stage(&mut watch, true).unwrap(), "c71");
        // An older species is filmed later, so the numbers shift.
        write_as(&run, "c65", 1, 1.0, 70, "two legs");
        assert_eq!(on_stage(&mut watch, true), None, "numbers shifted");
        write_as(&run, "c80", 1, 4.0, 60, "a neck");
        assert_eq!(on_stage(&mut watch, true), None, "a better one of the same species");
        write_as(&run, "c130", 2, 9.0, 50, "a neck");
        assert_eq!(on_stage(&mut watch, true), None, "a new generation");
        watch.pick(1, Some(watch.alike()[0].species));
        assert_eq!(on_stage(&mut watch, true).unwrap(), "c80", "until asked");
        watch.follow_run();
        assert_eq!(on_stage(&mut watch, true).unwrap(), "c130");
    }

    #[test]
    fn new_numbers_do_not_start_the_same_creature_again() {
        let run = folder("numbers");
        write_as(&run, "c70", 1, 3.0, 90, "a tail");
        let mut watch = Watch::new(&run).unwrap();
        assert_eq!(on_stage(&mut watch, true).unwrap(), "c70");
        write_as(&run, "c65", 1, 1.0, 70, "two legs");
        assert_eq!(on_stage(&mut watch, true), None);
    }
}
