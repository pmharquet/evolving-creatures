//! Reads the motion files written by `evolving_creatures.recording`.
//!
//! Everything stays in the simulator's axes: x forward, y left, z up.

use std::{
    fmt,
    fs::{self, File},
    io::Read,
    path::Path,
};

use bevy::math::{Quat, Vec3};
use serde::Deserialize;

use crate::course::{Course, Food, Layout};

pub const RAYS: usize = 8;
const MAGIC: &[u8; 7] = b"EVOPLAY";
/// Version 3 had one level of water by column, instead of one by cell.
const VERSIONS: &[u8] = b"34";

#[derive(Debug, Deserialize)]
pub struct Header {
    pub genome: Genome,
    pub frame_rate: f64,
    pub mass: f32,
    pub energy: f32,
    /// Between a joint and the block it holds, in meters.
    pub gap: f32,
    /// Both ends of each straight piece of bone.
    pub bones: Vec<[Spot; 2]>,
    /// The four points that each muscle goes through, the joint being in the middle.
    pub muscles: Vec<[Spot; 4]>,
    pub eyes: Vec<Eye>,
    /// None on endless flat ground.
    pub course: Option<Layout>,
    pub score: Score,
}

#[derive(Debug, Deserialize)]
pub struct Genome {
    pub id: String,
    pub parent: Option<String>,
    pub generation: u32,
    pub blocks: Vec<Block>,
    pub muscles: Vec<Muscle>,
    pub senses: Vec<Sense>,
}

/// It lies along its own x axis, from its joint.
#[derive(Debug, Deserialize)]
pub struct Block {
    pub id: String,
    pub size: [f32; 3],
}

#[derive(Debug, Deserialize)]
pub struct Muscle {
    pub force: f32,
}

#[derive(Debug, Deserialize)]
pub struct Sense {
    #[serde(rename = "type")]
    pub kind: String,
}

/// A place that moves with a block.
#[derive(Debug, Clone, Copy, Deserialize)]
pub struct Spot {
    pub block: usize,
    pub position: [f32; 3],
}

#[derive(Debug, Deserialize)]
pub struct Eye {
    #[serde(flatten)]
    pub spot: Spot,
    /// Directions, seen from the block.
    pub outward: [f32; 3],
    pub rays: Vec<[f32; 3]>,
}

impl Header {
    pub fn unit(&self) -> Unit {
        match &self.course {
            Some(layout) if !layout.food.is_empty() => Unit::Meals,
            _ => Unit::Meters,
        }
    }
}

/// What scores count.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Unit {
    Meters,
    Meals,
}

impl Unit {
    pub fn write(self, score: f32) -> String {
        match self {
            Unit::Meters => format!("{score:.2} m"),
            Unit::Meals => format!("{score:.1} meals"),
        }
    }
}

#[derive(Debug, Deserialize)]
pub struct Score {
    /// Meters, or meals in a meadow.
    #[serde(alias = "distance", alias = "meals")]
    pub value: f32,
    pub runs: u32,
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Seen {
    /// Or nothing at all, when the ray goes as far as an eye can see.
    Ground,
    Water,
    Food,
}

/// The creature at one instant.
#[derive(Debug, Clone, PartialEq)]
pub struct Pose {
    pub blocks: Vec<(Vec3, Quat)>,
    pub activations: Vec<f32>,
    pub energy: f32,
    pub center: Vec3,
    /// For each ray of each eye, how far it goes and what it ends on.
    pub sights: Vec<(f32, Seen)>,
}

#[derive(Debug)]
pub struct Replay {
    pub header: Header,
    pub course: Option<Course>,
    poses: Vec<Pose>,
}

#[derive(Debug, PartialEq)]
pub struct ReplayError(String);

impl fmt::Display for ReplayError {
    fn fmt(&self, f: &mut fmt::Formatter) -> fmt::Result {
        f.write_str(&self.0)
    }
}

impl std::error::Error for ReplayError {}

fn error<T>(message: impl Into<String>) -> Result<T, ReplayError> {
    Err(ReplayError(message.into()))
}

impl Replay {
    pub fn load(path: &Path) -> Result<Self, ReplayError> {
        let bytes = fs::read(path)
            .map_err(|e| ReplayError(format!("cannot read {}: {e}", path.display())))?;
        Self::parse(&bytes).map_err(|e| ReplayError(format!("{}: {e}", path.display())))
    }

    /// Who was filmed and how far it went, without reading the whole run.
    pub fn header(path: &Path) -> Result<Header, ReplayError> {
        let mut start = [0; 12];
        let mut file = File::open(path).map_err(|e| ReplayError(e.to_string()))?;
        file.read_exact(&mut start).map_err(|e| ReplayError(e.to_string()))?;
        let Some((_, size)) = version(&start) else {
            return error("not a replay file");
        };
        let size = u32::from_le_bytes(size.try_into().unwrap());
        let mut json = Vec::new();
        file.take(size.into()).read_to_end(&mut json).map_err(|e| ReplayError(e.to_string()))?;
        serde_json::from_slice(&json).map_err(|e| ReplayError(format!("bad header: {e}")))
    }

    pub fn parse(bytes: &[u8]) -> Result<Self, ReplayError> {
        let Some((version, rest)) = version(bytes) else {
            return error("not a replay file");
        };
        let Some((size, rest)) = rest.split_first_chunk::<4>() else {
            return error("the file is cut short");
        };
        let Some((json, mut frames)) = rest.split_at_checked(u32::from_le_bytes(*size) as usize)
        else {
            return error("the file is cut short");
        };
        let header: Header =
            serde_json::from_slice(json).map_err(|e| ReplayError(format!("bad header: {e}")))?;
        check(&header)?;

        let mut course = None;
        if let Some(layout) = &header.course {
            let cells = layout.rows * layout.columns;
            let levels = if version == b'3' { layout.columns } else { cells };
            let Some((ground, rest)) = frames.split_at_checked(4 * (cells + levels)) else {
                return error("the file is cut short");
            };
            let mut heights = floats(ground);
            let water = heights.split_off(cells).repeat(cells / levels);
            course = Some(Course { layout: layout.clone(), heights, water });
            frames = rest;
        }

        let (blocks, muscles) = (header.genome.blocks.len(), header.muscles.len());
        let frame_bytes = 4 * (7 * blocks + muscles + 4 + 2 * RAYS * header.eyes.len());
        if frames.is_empty() || !frames.len().is_multiple_of(frame_bytes) {
            return error("the file is cut short");
        }
        let poses = frames.chunks_exact(frame_bytes).map(|f| read_pose(f, blocks, muscles));
        Ok(Self { poses: poses.collect(), course, header })
    }

    pub fn frames(&self) -> &[Pose] {
        &self.poses
    }

    pub fn last_frame(&self) -> usize {
        self.poses.len() - 1
    }

    /// The pose at a position counted in frames. Whole positions return the recorded frame
    /// untouched; anything else blends its two neighbors.
    pub fn pose(&self, position: f64) -> Pose {
        let position = position.clamp(0.0, self.last_frame() as f64);
        let (index, share) = (position as usize, position.fract() as f32);
        let from = &self.poses[index];
        if share == 0.0 {
            return from.clone();
        }
        let to = &self.poses[index + 1];
        let mix = |a: f32, b: f32| a + (b - a) * share;
        Pose {
            blocks: std::iter::zip(&from.blocks, &to.blocks)
                .map(|(a, b)| (a.0.lerp(b.0, share), a.1.slerp(b.1, share)))
                .collect(),
            activations: std::iter::zip(&from.activations, &to.activations)
                .map(|(a, b)| mix(*a, *b))
                .collect(),
            energy: mix(from.energy, to.energy),
            center: from.center.lerp(to.center, share),
            // What a ray meets jumps from one thing to another: no blending.
            sights: from.sights.clone(),
        }
    }

    /// Meters covered since the first frame, measured like the score.
    pub fn distance(&self, pose: &Pose) -> f32 {
        pose.center.x - self.poses[0].center.x
    }

    /// All the food of a meadow. There is none on a course.
    pub fn food(&self) -> &[Food] {
        self.course.as_ref().map_or(&[], |course| &course.layout.food)
    }

    /// Pieces of food eaten so far.
    pub fn meals(&self, frame: usize) -> usize {
        self.food().iter().filter(|food| !food.is_left(frame)).count()
    }
}

/// The version of a replay file, and what follows.
fn version(bytes: &[u8]) -> Option<(u8, &[u8])> {
    let (version, rest) = bytes.strip_prefix(MAGIC)?.split_first()?;
    VERSIONS.contains(version).then_some((*version, rest))
}

fn check(header: &Header) -> Result<(), ReplayError> {
    let blocks = header.genome.blocks.len();
    if blocks == 0 || header.frame_rate <= 0.0 {
        return error("bad header: nothing to play");
    }
    if header.muscles.len() != header.genome.muscles.len() {
        return error("bad header: some muscles go nowhere");
    }
    let mut spots = (header.bones.iter().flatten())
        .chain(header.muscles.iter().flatten())
        .chain(header.eyes.iter().map(|eye| &eye.spot));
    if spots.any(|spot| spot.block >= blocks) {
        return error("bad header: a part is attached to nothing");
    }
    if header.eyes.iter().any(|eye| eye.rays.len() != RAYS) {
        return error("bad header: an eye has no rays");
    }
    Ok(())
}

fn floats(bytes: &[u8]) -> Vec<f32> {
    bytes.as_chunks::<4>().0.iter().map(|b| f32::from_le_bytes(*b)).collect()
}

fn read_pose(bytes: &[u8], blocks: usize, muscles: usize) -> Pose {
    let v = floats(bytes);
    let (body, rest) = v.split_at(7 * blocks);
    Pose {
        blocks: body
            .as_chunks::<7>()
            .0
            .iter()
            // The simulator writes quaternions w first.
            .map(|s| (Vec3::new(s[0], s[1], s[2]), Quat::from_xyzw(s[4], s[5], s[6], s[3])))
            .collect(),
        activations: rest[..muscles].to_vec(),
        energy: rest[muscles],
        center: Vec3::from_slice(&rest[muscles + 1..]),
        sights: rest[muscles + 4..]
            .as_chunks::<{ 2 * RAYS }>()
            .0
            .iter()
            .flat_map(|eye| {
                (0..RAYS).map(|i| {
                    let seen = match eye[RAYS + i] {
                        what if what > 1.5 => Seen::Food,
                        what if what > 0.5 => Seen::Water,
                        _ => Seen::Ground,
                    };
                    (eye[i], seen)
                })
            })
            .collect(),
    }
}

#[cfg(test)]
pub mod tests {
    use super::*;

    const HEADER: &str = r#"{"genome": {"id": "t", "parent": null, "generation": 2, "heading": 0,
        "blocks": [{"id": "a", "size": [0.4, 0.1, 0.1], "parent": null, "joint": null}],
        "muscles": [], "senses": [{"id": "b", "block": "a", "type": "balance"}]},
        "seed": 7, "course": null, "frame_rate": 50, "mass": 0.8, "energy": 1000, "gap": 0.01,
        "bones": [[{"block": 0, "position": [0, 0, 0]}, {"block": 0, "position": [0.3, 0, 0]}]],
        "muscles": [], "eyes": [], "score": {"distance": 1.5, "runs": 64}}"#;

    fn file(header: &str, frames: &[f32]) -> Vec<u8> {
        let mut bytes = [MAGIC, &b"3"[..]].concat();
        bytes.extend((header.len() as u32).to_le_bytes());
        bytes.extend(header.as_bytes());
        bytes.extend(frames.iter().flat_map(|v| v.to_le_bytes()));
        bytes
    }

    /// A replay file of one frame.
    pub fn bytes_of(id: &str, generation: u32, score: f32, block: &str) -> Vec<u8> {
        let header = HEADER
            .replace("\"id\": \"a\"", &format!("\"id\": \"{block}\""))
            .replace("\"id\": \"t\"", &format!("\"id\": \"{id}\""))
            .replace("\"generation\": 2", &format!("\"generation\": {generation}"))
            .replace("1.5", &score.to_string());
        file(&header, &[0.0, 0.0, 0.1, 1.0, 0.0, 0.0, 0.0, 900.0, 0.2, 0.0, 0.1])
    }

    /// Two frames: the block moves 1 m forward and turns a quarter turn left.
    pub fn sample() -> Replay {
        let half = std::f32::consts::FRAC_1_SQRT_2;
        let first = [0.0, 0.0, 0.1, 1.0, 0.0, 0.0, 0.0, 900.0, 0.2, 0.0, 0.1];
        let second = [1.0, 0.0, 0.1, half, 0.0, 0.0, half, 800.0, 1.2, 0.0, 0.1];
        Replay::parse(&file(HEADER, &[first, second].concat())).unwrap()
    }

    #[test]
    fn whole_positions_return_recorded_frames_untouched() {
        let replay = sample();
        assert_eq!(replay.pose(0.0), replay.frames()[0]);
        assert_eq!(replay.pose(1.0), replay.frames()[1]);
        assert_eq!(replay.pose(9.0), replay.frames()[1]);
        assert_eq!(replay.distance(&replay.pose(1.0)), 1.0);
    }

    #[test]
    fn positions_between_frames_are_blended() {
        let pose = sample().pose(0.5);
        assert_eq!(pose.blocks[0].0, Vec3::new(0.5, 0.0, 0.1));
        let forward = pose.blocks[0].1 * Vec3::X;
        assert!((forward.x - forward.y).abs() < 1e-6 && forward.x > 0.7);
        assert_eq!(pose.energy, 850.0);
    }

    #[test]
    fn quaternions_are_read_w_first() {
        let turned = sample().pose(1.0).blocks[0].1 * Vec3::X;
        assert!((turned - Vec3::Y).length() < 1e-6);
    }

    #[test]
    fn the_course_and_what_eyes_see_are_read() {
        let rays = ["[0, 0, 1]"; RAYS].join(",");
        let eye = format!(
            "\"eyes\": [{{\"block\": 0, \"position\": [0, 0, 0], \"outward\": [0, 0, 1],
              \"rays\": [{rays}]}}]"
        );
        let header = HEADER.replace("\"eyes\": []", &eye).replace(
            "\"course\": null",
            "\"course\": {\"rows\": 2, \"columns\": 3, \"cell\": 0.1, \"corner\": [0, 0],
                  \"corridor\": 4, \"block\": 10, \"kinds\": [\"flat\"]}",
        );
        let mut values = vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0, -1000.0, 0.5, -1000.0];
        let rows = values.len();
        values.extend([0.0; 11]);
        values.extend((0..8).map(|i| i as f32)); // distances
        values.extend([0.0, 1.0, 2.0, 0.0, 0.0, 0.0, 0.0, 0.0]); // then water, and food
        let replay = Replay::parse(&file(&header, &values)).unwrap();
        let course = replay.course.as_ref().unwrap();
        assert_eq!((course.heights[5], course.water[1], course.water[4]), (6.0, 0.5, 0.5));
        let sights = &replay.frames()[0].sights;
        let seen = [(0.0, Seen::Ground), (1.0, Seen::Water), (2.0, Seen::Food)];
        assert_eq!((sights.len(), &sights[..3]), (RAYS, &seen[..]));
        // The next version gives the water of every cell.
        values.splice(rows..rows, [-1000.0, 0.7, -1000.0]);
        let mut newer = file(&header, &values);
        newer[MAGIC.len()] = b'4';
        assert_eq!(Replay::parse(&newer).unwrap().course.unwrap().water[4], 0.7);
        newer[MAGIC.len()] = b'5';
        assert!(Replay::parse(&newer).unwrap_err().0.contains("not a replay"));
        let blind = header.replace(&rays, "[0, 0, 1]");
        assert!(Replay::parse(&file(&blind, &values)).unwrap_err().0.contains("no rays"));
    }

    #[test]
    fn damaged_files_are_refused() {
        let refused = |bytes: &[u8]| Replay::parse(bytes).unwrap_err().0;
        assert_eq!(refused(b"hello"), "not a replay file");
        let good = file(HEADER, &[0.0; 11]);
        assert_eq!(refused(&good[..good.len() - 1]), "the file is cut short");
        assert_eq!(refused(&good[..40]), "the file is cut short");
        assert_eq!(refused(&file(HEADER, &[])), "the file is cut short");
        let lost = HEADER.replace("\"block\": 0", "\"block\": 5");
        assert!(refused(&file(&lost, &[0.0; 11])).contains("attached to nothing"));
    }
}
