//! Follows an evolution while it runs: finds the best creature of each generation by itself, and
//! puts the newest one on stage as soon as its replay is written.

use std::{
    collections::{BTreeMap, HashMap},
    fs,
    path::{Path, PathBuf},
    time::SystemTime,
};

use bevy::prelude::*;

use crate::{
    playback::Playback,
    replay::Replay,
    scene::{CurrentReplay, Shown},
};

const PAUSE: f32 = 1.0; // seconds between two looks at the folder

#[derive(Debug, Clone, PartialEq)]
pub struct Champion {
    pub generation: u32,
    pub id: String,
    pub score: f32,
    file: PathBuf,
    written: SystemTime,
}

/// The replays of the run being watched.
#[derive(Resource, Debug)]
pub struct Watch {
    /// Holds one run or many; the run with the newest replay is followed.
    root: PathBuf,
    folder: PathBuf,
    /// Files already read, so that each one is opened once. None: not a replay we can show.
    read: HashMap<PathBuf, (SystemTime, Option<Champion>)>,
    /// The best of each generation, oldest first.
    pub champions: Vec<Champion>,
    /// None follows the newest generation.
    pub chosen: Option<u32>,
    on_stage: Option<Champion>,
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
            champions: Vec::new(),
            chosen: None,
            on_stage: None,
            asked: false,
        };
        watch.look();
        (!watch.champions.is_empty()).then_some(watch)
    }

    /// Reads what is new in the folder. True if the champions changed.
    fn look(&mut self) -> bool {
        let mut files = Vec::new();
        // Someone looking at an old generation stays in its run.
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
        let mut best = BTreeMap::<u32, Champion>::new();
        for (written, file) in files {
            if file.parent() != Some(&self.folder) {
                continue;
            }
            if let Some(found) = self.champion(&file, written)
                && best.get(&found.generation).is_none_or(|b| b.score < found.score)
            {
                best.insert(found.generation, found);
            }
        }
        let champions: Vec<_> = best.into_values().collect();
        // An unreadable folder is no reason to clear the stage.
        let changed = !champions.is_empty() && champions != self.champions;
        if changed {
            self.champions = champions;
        }
        changed
    }

    fn champion(&mut self, file: &Path, written: SystemTime) -> Option<Champion> {
        if let Some((seen, champion)) = self.read.get(file)
            && *seen == written
        {
            return champion.clone();
        }
        let champion = Replay::header(file).ok().map(|header| Champion {
            generation: header.genome.generation,
            id: header.genome.id,
            score: header.score.distance,
            file: file.to_path_buf(),
            written,
        });
        self.read.insert(file.to_path_buf(), (written, champion.clone()));
        champion
    }

    /// The one that should be on stage.
    pub fn wanted(&self) -> Option<&Champion> {
        let chosen = |c: &&Champion| self.chosen == Some(c.generation);
        self.champions.iter().find(chosen).or(self.champions.last())
    }

    /// The run's name: replays of an evolution lie one folder deeper.
    pub fn name(&self) -> String {
        let deeper = self.folder.file_name().is_some_and(|name| name == "replays");
        let run = if deeper { self.folder.parent() } else { Some(self.folder.as_path()) };
        run.and_then(Path::file_name).unwrap_or_default().to_string_lossy().into_owned()
    }

    /// Shows the best of a generation, and stays there; None goes back to the newest.
    pub fn choose(&mut self, generation: Option<u32>) {
        self.chosen = generation;
        self.asked = true;
    }

    /// Moves through the generations. Going past the newest follows the run again.
    pub fn turn(&mut self, forward: bool) {
        let Some(now) = self.wanted().map(|c| c.generation) else { return };
        let mut others = self.champions.iter().map(|c| c.generation);
        let next = if forward {
            others.find(|g| *g > now)
        } else {
            others.rfind(|g| *g < now).or(Some(now))
        };
        self.choose(next);
    }

    /// The replay to put on stage, if it must change. An unreadable one is tried again later.
    fn next(&mut self, playing: bool) -> Option<Replay> {
        let wanted = self.wanted()?.clone();
        if self.on_stage.as_ref() == Some(&wanted) {
            self.asked = false;
            return None;
        }
        // Pausing means looking closely: nothing leaves the stage by itself then.
        if !(playing || self.asked || self.on_stage.is_none()) {
            return None;
        }
        let replay = Replay::load(&wanted.file).ok()?;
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
        let folder = run.join("replays");
        fs::create_dir_all(&folder).unwrap();
        let path = folder.join(format!("{id}.replay"));
        fs::write(&path, bytes_of(id, generation, score)).unwrap();
        let time = SystemTime::now() - std::time::Duration::from_secs(age);
        fs::File::options().write(true).open(path).unwrap().set_modified(time).unwrap();
    }

    fn list(watch: &Watch) -> Vec<(u32, &str)> {
        watch.champions.iter().map(|c| (c.generation, c.id.as_str())).collect()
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
        fs::write(run.join("replays/c5.replay.part"), bytes_of("c5", 1, 9.0)).unwrap();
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
        assert_eq!((watch.chosen, on_stage(&mut watch, false).unwrap()), (Some(0), "c1".into()));
        watch.turn(false);
        assert_eq!(watch.chosen, Some(0));
        write(&new, "d1", 0, 5.0, 10);
        assert!(on_stage(&mut watch, true).is_none());
        watch.turn(true);
        watch.turn(true);
        assert_eq!((watch.chosen, on_stage(&mut watch, true).unwrap()), (None, "d1".into()));
        assert_eq!(watch.name(), "new");
    }
}
