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

#[derive(Debug, Clone, Deserialize)]
pub struct Layout {
    pub rows: usize,
    pub columns: usize,
    /// Size of a cell, and x and y of the first one, in meters.
    pub cell: f32,
    pub corner: [f32; 2],
    /// Distance between the two walls.
    pub corridor: f32,
    /// Length of a block, and the kind of each.
    pub block: f32,
    pub kinds: Vec<String>,
}

#[derive(Debug)]
pub struct Course {
    pub layout: Layout,
    /// Row by row, a row running forward.
    pub heights: Vec<f32>,
    /// Surface level of each column, far below the ground where it is dry.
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

    /// What the block at `x` is made of.
    pub fn kind(&self, x: f32) -> &str {
        let last = self.layout.kinds.len() - 1;
        &self.layout.kinds[((x / self.layout.block).max(0.0) as usize).min(last)]
    }

    /// First and last column of each pool, with its level.
    pub fn pools(&self) -> Vec<(usize, usize, f32)> {
        let mut pools: Vec<(usize, usize, f32)> = Vec::new();
        for (column, &level) in self.water.iter().enumerate().filter(|(_, l)| **l > -500.0) {
            match pools.last_mut() {
                Some(pool) if pool.1 + 1 == column && pool.2 == level => pool.1 = column,
                _ => pools.push((column, column, level)),
            }
        }
        pools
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
        for y in [-self.layout.corridor / 2.0, self.layout.corridor / 2.0] {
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
        let width = self.y(self.layout.rows - 1) - self.y(0);
        for (first, last, level) in self.pools() {
            let (start, end) = (self.x(first), self.x(last));
            stage.spawn((
                Mesh3d(meshes.add(Rectangle::new(end - start, width))),
                MeshMaterial3d(water.clone()),
                Transform::from_xyz(start.midpoint(end), 0.0, level),
                NotShadowCaster,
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
            corridor: 2.0,
            block: 2.0,
            kinds: vec!["up".into(), "pool".into()],
        };
        let heights = (0..12).map(|i| (i % 4) as f32 * 0.5).collect();
        Course { layout, heights, water: vec![-1000.0, 2.0, 2.0, -1000.0] }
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
        assert_eq!(
            (course.kind(-1.0), course.kind(2.5), course.kind(99.0)),
            ("up", "pool", "pool")
        );
        assert_eq!(course.pools(), [(1, 2, 2.0)]);
    }
}
