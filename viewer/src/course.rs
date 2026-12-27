//! The ground a creature crosses: relief, pools and food, cut clean where the walls stand.
//!
//! Meshes are built in the simulator's axes, like the creature, and hang from the stage.

use bevy::{
    asset::RenderAssetUsages,
    light::NotShadowCaster,
    mesh::{Indices, PrimitiveTopology},
    prelude::*,
};
use serde::Deserialize;

use crate::{
    food,
    paint::{Kind, Paint},
    scene::{Look, between},
};

/// Water levels below this one mean that there is none.
const DRY: f32 = -500.0;
/// How much earth is seen under the ground, where it is cut.
const EARTH: f32 = 0.5; // m

/// A piece of food, by its rank.
#[derive(Component)]
pub struct Piece(pub usize);

#[derive(Debug, Clone, Deserialize)]
pub struct Layout {
    pub rows: usize,
    pub columns: usize,
    /// Size of a cell, and x and y of the first one, in meters.
    pub cell: f32,
    pub corner: [f32; 2],
    /// Distance between the two walls, if there are any.
    pub corridor: Option<f32>,
    /// Length of a block, and the kind of each.
    pub block: f32,
    pub kinds: Vec<String>,
    /// Only in a meadow.
    #[serde(default)]
    pub food: Vec<Food>,
}

#[derive(Debug, Clone, Deserialize)]
pub struct Food {
    pub place: [f32; 3],
    /// The frame when it was eaten, if it was.
    pub eaten: Option<usize>,
}

impl Food {
    pub fn is_left(&self, frame: usize) -> bool {
        self.eaten.is_none_or(|eaten| frame < eaten)
    }
}

/// Flat pieces that share no corner, each facing its own way.
#[derive(Default)]
struct Sheet {
    positions: Vec<Vec3>,
    normals: Vec<Vec3>,
}

impl Sheet {
    /// Corners go around counterclockwise, seen from where it faces.
    fn square(&mut self, corners: [Vec3; 4], out: Vec3) {
        self.positions.extend(corners);
        self.normals.extend([out; 4]);
    }

    fn mesh(self) -> Mesh {
        let firsts = (0..self.positions.len() as u32).step_by(4);
        let indices = firsts.flat_map(|i| [0, 1, 2, 0, 2, 3].map(|k| i + k)).collect();
        Mesh::new(PrimitiveTopology::TriangleList, RenderAssetUsages::RENDER_WORLD)
            .with_inserted_attribute(Mesh::ATTRIBUTE_POSITION, self.positions)
            .with_inserted_attribute(Mesh::ATTRIBUTE_NORMAL, self.normals)
            .with_inserted_indices(Indices::U32(indices))
    }
}

#[derive(Debug)]
pub struct Course {
    pub layout: Layout,
    /// Row by row, a row running forward.
    pub heights: Vec<f32>,
    /// Surface level of each cell, far below the ground where it is dry.
    pub water: Vec<f32>,
}

impl Course {
    fn x(&self, column: usize) -> f32 {
        self.layout.corner[0] + self.layout.cell * column as f32
    }

    fn y(&self, row: usize) -> f32 {
        self.layout.corner[1] + self.layout.cell * row as f32
    }

    /// Height of the ground, between the four nearest cells.
    pub fn height(&self, x: f32, y: f32) -> f32 {
        let l = &self.layout;
        let place = |value: f32, start: f32, count: usize| {
            let position = ((value - start) / l.cell).clamp(0.0, count as f32 - 1.001);
            (position as usize, position.fract())
        };
        let (column, right) = place(x, l.corner[0], l.columns);
        let (row, left) = place(y, l.corner[1], l.rows);
        let at = |r: usize, c: usize| self.heights[r * l.columns + c];
        let near = at(row, column).lerp(at(row, column + 1), right);
        let far = at(row + 1, column).lerp(at(row + 1, column + 1), right);
        near.lerp(far, left)
    }

    /// What the ground is like at a place.
    pub fn kind(&self, x: f32, y: f32) -> &str {
        if !self.layout.food.is_empty() {
            let l = &self.layout;
            let near = |value: f32, start: f32, count: usize| {
                (((value - start) / l.cell).max(0.0) as usize).min(count - 1)
            };
            let row = near(y, l.corner[1], l.rows);
            let cell = row * l.columns + near(x, l.corner[0], l.columns);
            return if self.water[cell] > DRY {
                "pond"
            } else if self.height(x, y) > 0.02 {
                "hill"
            } else {
                "plain"
            };
        }
        let last = self.layout.kinds.len() - 1;
        &self.layout.kinds[((x / self.layout.block).max(0.0) as usize).min(last)]
    }

    /// Between which x and which y the ground lies: a creature never goes further.
    pub fn bounds(&self) -> (Vec2, Vec2) {
        let l = &self.layout;
        let mut low = Vec2::from(l.corner);
        let mut high = Vec2::new(self.x(l.columns - 1), self.y(l.rows - 1));
        if let Some(width) = l.corridor {
            (low.y, high.y) = (low.y.max(-width / 2.0), high.y.min(width / 2.0));
        }
        (low, high)
    }

    /// Rows and columns of the points inside the bounds.
    fn inside(&self) -> (Vec<usize>, Vec<usize>) {
        let (low, high) = self.bounds();
        let within = |value: f32, low: f32, high: f32| value > low - 0.01 && value < high + 0.01;
        (
            (0..self.layout.rows).filter(|&r| within(self.y(r), low.y, high.y)).collect(),
            (0..self.layout.columns).filter(|&c| within(self.x(c), low.x, high.x)).collect(),
        )
    }

    /// Along each side of the ground: which way it faces, and its points with the earth, or the
    /// water, on their left.
    fn sides(&self) -> [(Vec3, Vec<(usize, usize)>); 4] {
        let (rows, columns) = self.inside();
        let (bottom, top) = (rows[0], rows[rows.len() - 1]);
        let (back, front) = (columns[0], columns[columns.len() - 1]);
        [
            (Vec3::NEG_Y, columns.iter().map(|&c| (bottom, c)).collect()),
            (Vec3::X, rows.iter().map(|&r| (r, front)).collect()),
            (Vec3::Y, columns.iter().rev().map(|&c| (top, c)).collect()),
            (Vec3::NEG_X, rows.iter().rev().map(|&r| (r, back)).collect()),
        ]
    }

    fn cell(&self, (row, column): (usize, usize)) -> usize {
        row * self.layout.columns + column
    }

    /// The surface of every pool and pond, as squares around wet cells: the ground hides what
    /// sticks out of the banks. A pool cut by a wall is seen from the side too.
    fn surface(&self) -> Option<Mesh> {
        let (low, high) = self.bounds();
        let mut sheet = Sheet::default();
        // Neighbors count their common edge from the same number: any gap would show.
        let edge = |i: usize| (i as f32 - 0.5) * self.layout.cell;
        for (cell, &level) in self.water.iter().enumerate().filter(|(_, level)| **level > DRY) {
            let (row, column) = (cell / self.layout.columns, cell % self.layout.columns);
            let corners = [(0, 0), (1, 0), (1, 1), (0, 1)].map(|(right, up)| {
                let place = Vec2::new(edge(column + right), edge(row + up));
                (Vec2::from(self.layout.corner) + place).clamp(low, high).extend(level)
            });
            sheet.square(corners, Vec3::Z);
        }
        for (out, points) in self.sides() {
            for pair in points.windows(2) {
                let [a, b] = [0, 1].map(|i| self.cell(pair[i]));
                let level = self.water[a].min(self.water[b]);
                let ends = [(pair[0], a), (pair[1], b)]
                    .map(|((r, c), cell)| Vec3::new(self.x(c), self.y(r), self.heights[cell]));
                if level > ends[0].z.min(ends[1].z) {
                    let [below, next] = ends.map(|p| p.with_z(p.z.min(level)));
                    sheet.square([below, next, next.with_z(level), below.with_z(level)], out);
                }
            }
        }
        (!sheet.positions.is_empty()).then(|| sheet.mesh())
    }

    fn relief(&self) -> Mesh {
        let (rows, columns) = self.inside();
        let (mut positions, mut indices) = (Vec::new(), Vec::new());
        for (i, &row) in rows.iter().enumerate() {
            for (j, &column) in columns.iter().enumerate() {
                let height = self.heights[self.cell((row, column))];
                positions.push([self.x(column), self.y(row), height]);
                if i + 1 < rows.len() && j + 1 < columns.len() {
                    let near = (i * columns.len() + j) as u32;
                    let far = near + columns.len() as u32;
                    indices.extend([near, near + 1, far + 1, near, far + 1, far]);
                }
            }
        }
        let mut mesh = Mesh::new(PrimitiveTopology::TriangleList, RenderAssetUsages::RENDER_WORLD)
            .with_inserted_attribute(Mesh::ATTRIBUTE_POSITION, positions)
            .with_inserted_indices(Indices::U32(indices));
        mesh.compute_smooth_normals();
        mesh
    }

    /// The earth under the ground, where it is cut.
    fn earth(&self) -> Mesh {
        let mut sheet = Sheet::default();
        for (out, points) in self.sides() {
            for pair in points.windows(2) {
                let [a, b] = [0, 1].map(|i| {
                    let (row, column) = pair[i];
                    Vec3::new(self.x(column), self.y(row), self.heights[self.cell(pair[i])])
                });
                sheet.square([a - Vec3::Z * EARTH, b - Vec3::Z * EARTH, b, a], out);
            }
        }
        sheet.mesh()
    }

    pub fn spawn(
        &self,
        stage: &mut ChildSpawnerCommands,
        meshes: &mut Assets<Mesh>,
        paints: &mut Assets<Paint>,
        map: Handle<Image>,
        look: &Look,
    ) {
        let ground = paints.add(Paint::land(Kind::Ground, map.clone(), Some(self)));
        for mesh in [self.relief(), self.earth()] {
            stage.spawn((Mesh3d(meshes.add(mesh)), MeshMaterial3d(ground.clone())));
        }
        if let Some(surface) = self.surface() {
            stage.spawn((
                Mesh3d(meshes.add(surface)),
                MeshMaterial3d(paints.add(Paint::land(Kind::Water, map, Some(self)))),
                Transform::default(),
                NotShadowCaster,
            ));
        }
        if self.layout.food.is_empty() {
            return;
        }
        let fruit = meshes.add(food::mesh());
        let ripe = paints.add(Paint::solid(LinearRgba::WHITE, 0.6));
        let stalk = paints.add(Paint::solid(food::STALK, 0.0));
        for (i, food) in self.layout.food.iter().enumerate() {
            let place = Vec3::from(food.place);
            // Each one turned its own way.
            let turn = Quat::from_rotation_z(2.4 * i as f32);
            let mut piece = stage.spawn((
                Mesh3d(fruit.clone()),
                MeshMaterial3d(ripe.clone()),
                Transform::from_translation(place).with_rotation(turn),
                Piece(i),
            ));
            // In a pond it hangs off the bottom: a stalk holds it.
            let foot = Vec3::NEG_Z * food::RADIUS;
            let ground = Vec3::NEG_Z * (place.z - self.height(place.x, place.y));
            if ground.distance(foot) > 0.02 {
                piece.with_child((
                    Mesh3d(look.rod.clone()),
                    MeshMaterial3d(stalk.clone()),
                    between(ground, foot, 0.008),
                ));
            }
        }
    }
}

#[cfg(test)]
pub mod tests {
    use super::*;

    /// 3 rows by 4 columns of 1 m: a slope of 1 in 2, wet in the middle.
    pub fn slope() -> Course {
        let layout = Layout {
            rows: 3,
            columns: 4,
            cell: 1.0,
            corner: [0.0, -1.0],
            corridor: Some(2.0),
            block: 2.0,
            kinds: vec!["up".into(), "pool".into()],
            food: Vec::new(),
        };
        let heights = (0..12).map(|i| (i % 4) as f32 * 0.5).collect();
        Course { layout, heights, water: [-1000.0, 2.0, 2.0, -1000.0].repeat(3) }
    }

    #[test]
    fn heights_are_read_between_cells_and_held_past_the_edges() {
        let course = slope();
        assert_eq!(course.height(1.5, 0.25), 0.75);
        assert!((course.height(50.0, 9.0) - 1.5).abs() < 0.01);
        assert_eq!(course.height(-3.0, 0.0), 0.0);
    }

    #[test]
    fn blocks_and_pools_are_found() {
        let course = slope();
        let kinds = [-1.0, 2.5, 99.0].map(|x| course.kind(x, 0.0));
        assert_eq!(kinds, ["up", "pool", "pool"]);
        // Squares around 6 wet cells, and the 4 sides of the pool where walls cut it.
        assert_eq!(course.surface().unwrap().count_vertices(), 4 * (6 + 2));
    }

    #[test]
    fn the_ground_is_cut_at_the_walls_and_shows_its_earth() {
        let mut course = slope();
        course.layout.corridor = Some(1.0);
        course.layout.corner = [0.0, -0.5];
        course.layout.cell = 0.5;
        assert_eq!(course.bounds(), (Vec2::new(0.0, -0.5), Vec2::new(1.5, 0.5)));
        course.layout.corridor = Some(0.9);
        assert_eq!(course.bounds().1, Vec2::new(1.5, 0.45));
        course.layout.corridor = None;
        assert_eq!(course.relief().count_vertices(), 12);
        let earth = course.earth();
        assert_eq!(earth.count_vertices(), 4 * (3 + 2 + 3 + 2));
        // Every piece faces away from the middle.
        let read = |attribute| earth.attribute(attribute).unwrap().as_float3().unwrap();
        let (positions, normals) = (read(Mesh::ATTRIBUTE_POSITION), read(Mesh::ATTRIBUTE_NORMAL));
        for (corners, normal) in positions.chunks(4).zip(normals.chunks(4)) {
            let [a, b, c] = [0, 1, 2].map(|i| Vec3::from(corners[i]));
            let out = Vec3::from(normal[0]);
            assert!((b - a).cross(c - a).dot(out) > 0.0);
            assert!((a - Vec3::new(0.75, 0.0, 0.0)).dot(out) > 0.0);
        }
    }

    #[test]
    fn a_meadow_has_a_plain_a_hill_and_a_pond() {
        let mut course = slope();
        course.layout.food = vec![Food { place: [0.0; 3], eaten: Some(3) }];
        let places = [0.0, 1.0, 3.0].map(|x| course.kind(x, 0.0));
        assert_eq!(places, ["plain", "pond", "hill"]);
        let left = [2, 3].map(|frame| course.layout.food[0].is_left(frame));
        assert_eq!(left, [true, false]);
    }
}
