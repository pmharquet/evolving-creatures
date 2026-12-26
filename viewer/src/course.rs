//! The ground a creature crosses: relief, pools and the edges of the corridor.
//!
//! Meshes are built in the simulator's axes, like the creature, and hang from the stage.

use bevy::{
    asset::RenderAssetUsages,
    light::NotShadowCaster,
    mesh::{Indices, PrimitiveTopology},
    prelude::*,
};
use serde::Deserialize;

/// Water levels below this one mean that there is none.
const DRY: f32 = -500.0;
/// As large as what a creature eats.
const FOOD_RADIUS: f32 = 0.1;
pub const RIPE: Color = Color::srgb(0.42, 0.66, 0.16);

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

    /// The surface of every pool and pond, as squares around wet cells. The ground hides what
    /// sticks out of the banks.
    fn surface(&self) -> Option<Mesh> {
        let l = &self.layout;
        let (mut positions, mut indices) = (Vec::new(), Vec::new());
        for (cell, &level) in self.water.iter().enumerate().filter(|(_, level)| **level > DRY) {
            let (x, y) = (self.x(cell % l.columns), self.y(cell / l.columns));
            let (first, half) = (positions.len() as u32, l.cell / 2.0);
            positions.extend(
                [(-1.0, -1.0), (1.0, -1.0), (1.0, 1.0), (-1.0, 1.0)]
                    .map(|(a, b)| [x + a * half, y + b * half, level]),
            );
            indices.extend([0, 1, 2, 0, 2, 3].map(|i| first + i));
        }
        (!positions.is_empty()).then(|| {
            Mesh::new(PrimitiveTopology::TriangleList, RenderAssetUsages::RENDER_WORLD)
                .with_inserted_attribute(
                    Mesh::ATTRIBUTE_NORMAL,
                    vec![[0.0, 0.0, 1.0]; positions.len()],
                )
                .with_inserted_attribute(Mesh::ATTRIBUTE_POSITION, positions)
                .with_inserted_indices(Indices::U32(indices))
        })
    }

    fn relief(&self, square: f32) -> Mesh {
        let l = &self.layout;
        let (mut positions, mut uvs, mut indices) = (Vec::new(), Vec::new(), Vec::new());
        for row in 0..l.rows {
            for column in 0..l.columns {
                let (x, y) = (self.x(column), self.y(row));
                positions.push([x, y, self.heights[row * l.columns + column]]);
                uvs.push([x / (2.0 * square), y / (2.0 * square)]);
                if row + 1 < l.rows && column + 1 < l.columns {
                    let near = (row * l.columns + column) as u32;
                    let far = near + l.columns as u32;
                    indices.extend([near, near + 1, far + 1, near, far + 1, far]);
                }
            }
        }
        let mut mesh = Mesh::new(PrimitiveTopology::TriangleList, RenderAssetUsages::RENDER_WORLD)
            .with_inserted_attribute(Mesh::ATTRIBUTE_POSITION, positions)
            .with_inserted_attribute(Mesh::ATTRIBUTE_UV_0, uvs)
            .with_inserted_indices(Indices::U32(indices));
        mesh.compute_smooth_normals();
        mesh
    }

    /// A thin line on the ground along one wall.
    fn edge(&self, y: f32) -> Mesh {
        let half = 0.02;
        let (mut positions, mut indices) = (Vec::new(), Vec::new());
        for column in 0..self.layout.columns {
            let x = self.x(column);
            let z = self.height(x, y) + 0.006;
            let next = positions.len() as u32;
            positions.extend([[x, y - half, z], [x, y + half, z]]);
            if column > 0 {
                indices.extend([next - 2, next, next + 1, next - 2, next + 1, next - 1]);
            }
        }
        Mesh::new(PrimitiveTopology::TriangleList, RenderAssetUsages::RENDER_WORLD)
            .with_inserted_attribute(Mesh::ATTRIBUTE_NORMAL, vec![[0.0, 0.0, 1.0]; positions.len()])
            .with_inserted_attribute(Mesh::ATTRIBUTE_POSITION, positions)
            .with_inserted_indices(Indices::U32(indices))
    }

    pub fn spawn(
        &self,
        stage: &mut ChildSpawnerCommands,
        meshes: &mut Assets<Mesh>,
        materials: &mut Assets<StandardMaterial>,
        ground: StandardMaterial,
        square: f32,
    ) {
        stage.spawn((
            Mesh3d(meshes.add(self.relief(square))),
            MeshMaterial3d(materials.add(ground)),
        ));
        let line = materials.add(StandardMaterial {
            base_color: Color::srgb(0.45, 0.47, 0.50),
            unlit: true,
            ..default()
        });
        for y in self.layout.corridor.iter().flat_map(|width| [-width / 2.0, width / 2.0]) {
            stage.spawn((
                Mesh3d(meshes.add(self.edge(y))),
                MeshMaterial3d(line.clone()),
                NotShadowCaster,
            ));
        }
        let water = materials.add(StandardMaterial {
            base_color: Color::srgba(0.20, 0.52, 0.78, 0.45),
            alpha_mode: AlphaMode::Blend,
            perceptual_roughness: 0.08,
            ..default()
        });
        if let Some(surface) = self.surface() {
            stage.spawn((
                Mesh3d(meshes.add(surface)),
                MeshMaterial3d(water),
                Transform::default(),
                NotShadowCaster,
            ));
        }
        let ball = meshes.add(Sphere::new(FOOD_RADIUS));
        let ripe = materials.add(StandardMaterial {
            base_color: RIPE,
            perceptual_roughness: 0.45,
            ..default()
        });
        for (i, food) in self.layout.food.iter().enumerate() {
            stage.spawn((
                Mesh3d(ball.clone()),
                MeshMaterial3d(ripe.clone()),
                Transform::from_translation(food.place.into()),
                Piece(i),
            ));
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
        assert_eq!(course.surface().unwrap().count_vertices(), 4 * 6);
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
