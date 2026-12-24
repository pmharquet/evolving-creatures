//! Reads the motion files written by `evolving_creatures.recording`.
//!
//! Everything stays in the simulator's axes: x forward, y left, z up.

use std::{collections::HashMap, fmt, fs, path::Path};

use bevy::math::{Quat, Vec3};
use serde::Deserialize;

const MAGIC: &[u8; 8] = b"EVOPLAY1";

#[derive(Debug, Deserialize)]
pub struct Header {
    pub genome: Genome,
    pub frame_rate: f64,
    pub mass: f32,
    pub energy: f32,
    /// Where each organ sits, by organ id: two points for a muscle, one for the others.
    pub anchors: HashMap<String, Vec<Anchor>>,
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
}

#[derive(Debug)]
pub struct Replay {
    pub header: Header,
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
        let Some((json, frames)) = rest.split_at_checked(u32::from_le_bytes(*size) as usize) else {
            return error("the file is cut short");
        };
        let header: Header =
            serde_json::from_slice(json).map_err(|e| ReplayError(format!("bad header: {e}")))?;
        check(&header)?;

        let (segments, muscles) = (header.genome.segments.len(), header.genome.muscles().count());
        let frame_bytes = 4 * (7 * segments + muscles + 4);
        if frames.is_empty() || !frames.len().is_multiple_of(frame_bytes) {
            return error("the file is cut short");
        }
        let poses = frames.chunks_exact(frame_bytes).map(|f| read_pose(f, segments, muscles));
        Ok(Self { poses: poses.collect(), header })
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
    }
    Ok(())
}

fn read_pose(bytes: &[u8], segments: usize, muscles: usize) -> Pose {
    let v: Vec<f32> = bytes.as_chunks::<4>().0.iter().map(|b| f32::from_le_bytes(*b)).collect();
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
    }
}

#[cfg(test)]
pub mod tests {
    use super::*;

    const HEADER: &str = r#"{"genome": {"id": "t", "parent": null, "generation": 2, "heading": 0,
        "segments": [{"id": "a", "length": 0.4, "radius": 0.05, "parent": null, "joint": null}],
        "organs": [{"id": "r", "type": "reserve", "mass": 0.3}]},
        "course_seed": 7, "frame_rate": 50, "mass": 0.8, "energy": 1000,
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
