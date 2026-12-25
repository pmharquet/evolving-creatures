//! The playback clock: which frame is on screen, and how fast it moves.

use bevy::prelude::*;

const SPEEDS: [f64; 6] = [0.1, 0.25, 0.5, 1.0, 2.0, 4.0];
const NORMAL: usize = 3;

#[derive(Resource, Debug)]
pub struct Playback {
    /// Counted in frames, so that pausing and stepping land exactly on recorded frames.
    pub position: f64,
    pub playing: bool,
    /// Starts again by itself when the end is reached.
    pub repeat: bool,
    last_frame: f64,
    frame_rate: f64,
    speed: usize,
}

impl Playback {
    pub fn new(last_frame: usize, frame_rate: f64) -> Self {
        Self {
            position: 0.0,
            playing: true,
            repeat: false,
            last_frame: last_frame as f64,
            frame_rate,
            speed: NORMAL,
        }
    }

    /// The start of another recording, at the same pace.
    pub fn restart(&mut self, last_frame: usize, frame_rate: f64) {
        (self.last_frame, self.frame_rate) = (last_frame as f64, frame_rate);
        self.position = 0.0;
    }

    pub fn advance(&mut self, seconds: f64) {
        if !self.playing {
            return;
        }
        self.position += seconds * self.frame_rate * self.speed();
        if self.position >= self.last_frame {
            self.position = if self.repeat { 0.0 } else { self.last_frame };
            self.playing = self.repeat;
        }
    }

    /// Plays from the start again when the end was reached.
    pub fn toggle(&mut self) {
        if !self.playing && self.position >= self.last_frame {
            self.position = 0.0;
        }
        self.playing = !self.playing;
    }

    pub fn step(&mut self, frames: f64) {
        self.playing = false;
        self.position = (self.position.round() + frames).clamp(0.0, self.last_frame);
    }

    /// Jumps to a share of the whole run, on the nearest recorded frame.
    pub fn seek(&mut self, share: f64) {
        self.position = (share.clamp(0.0, 1.0) * self.last_frame).round();
    }

    pub fn faster(&mut self) {
        self.speed = (self.speed + 1).min(SPEEDS.len() - 1);
    }

    pub fn slower(&mut self) {
        self.speed = self.speed.saturating_sub(1);
    }

    pub fn speed(&self) -> f64 {
        SPEEDS[self.speed]
    }

    pub fn seconds(&self) -> f64 {
        self.position / self.frame_rate
    }

    pub fn duration(&self) -> f64 {
        self.last_frame / self.frame_rate
    }

    pub fn share(&self) -> f64 {
        if self.last_frame > 0.0 { self.position / self.last_frame } else { 0.0 }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn plays_at_the_recorded_rate_and_stops_at_the_end() {
        let mut p = Playback::new(100, 50.0);
        p.advance(0.5);
        assert_eq!(p.position, 25.0);
        p.advance(10.0);
        assert_eq!((p.position, p.playing), (100.0, false));
        p.toggle();
        assert_eq!((p.position, p.playing), (0.0, true));
    }

    #[test]
    fn a_followed_run_repeats_and_keeps_its_pace_for_the_next() {
        let mut p = Playback { repeat: true, ..Playback::new(100, 50.0) };
        p.faster();
        p.advance(1.0);
        assert_eq!((p.position, p.playing), (0.0, true));
        p.restart(300, 50.0);
        assert_eq!((p.speed(), p.duration(), p.playing), (2.0, 6.0, true));
    }

    #[test]
    fn slow_motion_only_changes_the_pace() {
        let mut p = Playback::new(100, 50.0);
        p.slower();
        p.slower();
        assert_eq!(p.speed(), 0.25);
        p.advance(1.0);
        assert_eq!(p.position, 12.5);
        for _ in 0..9 {
            p.slower();
        }
        assert_eq!(p.speed(), 0.1);
    }

    #[test]
    fn stepping_and_seeking_land_on_recorded_frames() {
        let mut p = Playback::new(100, 50.0);
        p.position = 12.4;
        p.step(1.0);
        assert_eq!((p.position, p.playing), (13.0, false));
        p.step(-50.0);
        assert_eq!(p.position, 0.0);
        p.seek(0.333);
        assert_eq!(p.position, 33.0);
    }
}
