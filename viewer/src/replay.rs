//! Reads the motion files written by `evolving_creatures.recording`.
//!
//! Everything stays in the simulator's axes: x forward, y left, z up.

use std::{collections::HashMap, fmt, fs, path::Path};

use bevy::math::{Quat, Vec3};
use serde::Deserialize;

use crate::course::{Course, Layout};

pub const RAYS: usize = 8;
const MAGIC: &[u8; 8] = b"EVOPLAY2";

#[derive(Debug, Deserialize)]
pub struct Header {
    pub genome: Genome,
    pub frame_rate: f64,
    pub mass: f32,
    pub energy: f32,
    /// Where each organ sits, by organ id: two points for a muscle, one for the others.
    pub anchors: HashMap<String, Vec<Anchor>>,
    /// Directions of the rays of each eye, seen from the segment that carries it.
    pub rays: HashMap<String, Vec<[f32; 3]>>,
    /// None on endless flat ground.
    pub course: Option<Layout>,
    /// Length of the slice that each inner organ fills in its segment, by organ id.
    #[serde(default)]
    pub rooms: HashMap<String, f32>,
    pub score: Score,
}

#[derive(Debug, Deserialize)]
pub struct Genome {
    pub id: String,
    pub parent: Option<String>,
    pub generation: u32,
    pub segments: Vec<Segment>,
    pub organs: Vec<Organ>,
}

#[derive(Debug, Deserialize)]
pub struct Segment {
    pub length: f32,
    pub radius: f32,
}

#[derive(Debug, Deserialize)]
pub struct Organ {
    pub id: String,
    #[serde(rename = "type")]
    pub kind: String,
    pub force: Option<f32>,
}

#[derive(Debug, Clone, Copy, Deserialize)]
pub struct Anchor {
    pub segment: usize,
    pub position: [f32; 3],
}

#[derive(Debug, Deserialize)]
pub struct Score {
    pub distance: f32,
    pub runs: u32,
}

/// The creature at one instant.
#[derive(Debug, Clone, PartialEq)]
pub struct Pose {
    pub segments: Vec<(Vec3, Quat)>,
    pub activations: Vec<f32>,
    pub energy: f32,
    pub center: Vec3,
    /// For each ray of each eye, how far it goes and whether it ends on water.
    pub sights: Vec<(f32, bool)>,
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

impl Genome {
    pub fn muscles(&self) -> impl Iterator<Item = &Organ> {
        self.organs.iter().filter(|o| o.kind == "muscle")
    }

    pub fn eyes(&self) -> impl Iterator<Item = &Organ> {
        self.organs.iter().filter(|o| o.kind == "eye")
    }
}

impl Replay {
    pub fn load(path: &Path) -> Result<Self, ReplayError> {
        let bytes = fs::read(path)
            .map_err(|e| ReplayError(format!("cannot read {}: {e}", path.display())))?;
        Self::parse(&bytes).map_err(|e| ReplayError(format!("{}: {e}", path.display())))
    }

    pub fn parse(bytes: &[u8]) -> Result<Self, ReplayError> {
        let Some(rest) = bytes.strip_prefix(MAGIC) else {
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
            let (cells, columns) = (layout.rows * layout.columns, layout.columns);
            let Some((ground, rest)) = frames.split_at_checked(4 * (cells + columns)) else {
                return error("the file is cut short");
            };
            let mut heights = floats(ground);
            let water = heights.split_off(cells);
            course = Some(Course { layout: layout.clone(), heights, water });
            frames = rest;
        }

        let (segments, muscles) = (header.genome.segments.len(), header.genome.muscles().count());
        let frame_bytes =
            4 * (7 * segments + muscles + 4 + 2 * RAYS * header.genome.eyes().count());
        if frames.is_empty() || !frames.len().is_multiple_of(frame_bytes) {
            return error("the file is cut short");
        }
        let poses = frames.chunks_exact(frame_bytes).map(|f| read_pose(f, segments, muscles));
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
            segments: std::iter::zip(&from.segments, &to.segments)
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
}

fn check(header: &Header) -> Result<(), ReplayError> {
    let segments = header.genome.segments.len();
    if segments == 0 || header.frame_rate <= 0.0 {
        return error("bad header: nothing to play");
    }
    for organ in &header.genome.organs {
        let expected = if organ.kind == "muscle" { 2 } else { 1 };
        let anchors = header.anchors.get(&organ.id).map_or(&[][..], Vec::as_slice);
        if anchors.len() != expected || anchors.iter().any(|a| a.segment >= segments) {
            return error(format!("bad header: organ {} is attached to nothing", organ.id));
        }
        if organ.kind == "eye" && header.rays.get(&organ.id).map_or(0, Vec::len) != RAYS {
            return error(format!("bad header: eye {} has no rays", organ.id));
        }
    }
    Ok(())
}

fn floats(bytes: &[u8]) -> Vec<f32> {
    bytes.as_chunks::<4>().0.iter().map(|b| f32::from_le_bytes(*b)).collect()
}

fn read_pose(bytes: &[u8], segments: usize, muscles: usize) -> Pose {
    let v = floats(bytes);
    let (body, rest) = v.split_at(7 * segments);
    Pose {
        segments: body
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
            .flat_map(|eye| (0..RAYS).map(|i| (eye[i], eye[RAYS + i] > 0.5)))
            .collect(),
    }
}

#[cfg(test)]
pub mod tests {
    use super::*;

    const HEADER: &str = r#"{"genome": {"id": "t", "parent": null, "generation": 2, "heading": 0,
        "segments": [{"id": "a", "length": 0.4, "radius": 0.05, "parent": null, "joint": null}],
        "organs": [{"id": "r", "type": "reserve", "mass": 0.3}]},
        "seed": 7, "course": null, "rays": {}, "frame_rate": 50, "mass": 0.8, "energy": 1000,
        "anchors": {"r": [{"segment": 0, "position": [0.2, 0, 0.05]}]},
        "score": {"distance": 1.5, "runs": 64}}"#;

    fn file(header: &str, frames: &[f32]) -> Vec<u8> {
        let mut bytes = MAGIC.to_vec();
        bytes.extend((header.len() as u32).to_le_bytes());
        bytes.extend(header.as_bytes());
        bytes.extend(frames.iter().flat_map(|v| v.to_le_bytes()));
        bytes
    }

    /// Two frames: the segment moves 1 m forward and turns a quarter turn left.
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
        assert_eq!(pose.segments[0].0, Vec3::new(0.5, 0.0, 0.1));
        let forward = pose.segments[0].1 * Vec3::X;
        assert!((forward.x - forward.y).abs() < 1e-6 && forward.x > 0.7);
        assert_eq!(pose.energy, 850.0);
    }

    #[test]
    fn quaternions_are_read_w_first() {
        let turned = sample().pose(1.0).segments[0].1 * Vec3::X;
        assert!((turned - Vec3::Y).length() < 1e-6);
    }

    #[test]
    fn the_course_and_what_eyes_see_are_read() {
        let rays = format!("\"rays\": {{\"r\": [{}]}}", ["[0, 0, 1]"; RAYS].join(","));
        let header =
            HEADER.replace("\"reserve\"", "\"eye\"").replace("\"rays\": {}", &rays).replace(
                "\"course\": null",
                "\"course\": {\"rows\": 2, \"columns\": 3, \"cell\": 0.1, \"corner\": [0, 0],
                  \"corridor\": 4, \"block\": 10, \"kinds\": [\"flat\"]}",
            );
        let mut values = vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0, -1000.0, 0.5, -1000.0];
        values.extend([0.0; 11]);
        values.extend((0..8).map(|i| i as f32)); // distances
        values.extend([0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]); // the second ray meets water
        let replay = Replay::parse(&file(&header, &values)).unwrap();
        let course = replay.course.as_ref().unwrap();
        assert_eq!((course.heights[5], course.water[1]), (6.0, 0.5));
        let sights = &replay.frames()[0].sights;
        assert_eq!((sights.len(), sights[1], sights[7]), (RAYS, (1.0, true), (7.0, false)));
        let blind = header.replace(&rays, "\"rays\": {}");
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
        let lost = HEADER.replace("\"segment\": 0", "\"segment\": 5");
        assert!(refused(&file(&lost, &[0.0; 11])).contains("organ r is attached to nothing"));
    }
}
