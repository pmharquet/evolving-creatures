//! What everything on stage is painted with. `look.wesl` holds the light and the colors that go
//! with it: a low warm sun, a pale sky, and air that hides what is far.
//!
//! The style is that of the greenhouse in the author's portfolio, brought back to true sizes.

use bevy::{
    asset::{RenderAssetUsages, embedded_asset},
    mesh::MeshVertexBufferLayoutRef,
    pbr::{MaterialPipeline, MaterialPipelineKey},
    prelude::*,
    reflect::TypePath,
    render::render_resource::{
        AsBindGroup, Extent3d, RenderPipelineDescriptor, ShaderType, SpecializedMeshPipelineError,
        TextureDimension, TextureFormat,
    },
    shader::ShaderRef,
};

use crate::course::Course;

/// Where the sun is: low, behind and to the left.
pub const SUN: Vec3 = Vec3::new(-3.0, 2.8, -1.4);
/// Two for each block of the largest creature.
pub const FEET: usize = 24;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Kind {
    Solid,
    Eye,
    Glass,
    Ground,
    Grass,
    Water,
    Sky,
}

#[derive(Debug, Clone, Default, ShaderType)]
pub struct Look {
    /// A color and how much it shines. Of grass: where the creature is and how far it reaches.
    pub tint: Vec4,
    sun: Vec3,
    corner: Vec2,
    cell: f32,
    /// Where the ground ends, as x and z.
    low: Vec2,
    high: Vec2,
    /// For each block: where it starts and its radius, where it ends and its half height.
    pub feet: [Vec4; FEET],
}

#[derive(Asset, TypePath, AsBindGroup, Debug, Clone)]
#[bind_group_data(Kind)]
pub struct Paint {
    #[uniform(0)]
    pub look: Look,
    #[texture(1, filterable = false)]
    map: Option<Handle<Image>>,
    kind: Kind,
}

impl From<&Paint> for Kind {
    fn from(paint: &Paint) -> Self {
        paint.kind
    }
}

impl Paint {
    pub fn new(kind: Kind) -> Self {
        Self { look: Look { sun: SUN.normalize(), ..default() }, map: None, kind }
    }

    pub fn solid(color: LinearRgba, shine: f32) -> Self {
        let mut paint = Self::new(Kind::Solid);
        paint.look.tint = color.to_vec3().extend(shine);
        paint
    }

    pub fn eye(white: LinearRgba) -> Self {
        Self { kind: Kind::Eye, ..Self::solid(white, 0.0) }
    }

    /// What lies on the ground or covers it must know its height.
    pub fn land(kind: Kind, map: Handle<Image>, course: Option<&Course>) -> Self {
        let mut paint = Self { map: Some(map), ..Self::new(kind) };
        let (low, high) = course.map_or((Vec2::splat(-1e6), Vec2::splat(1e6)), Course::bounds);
        (paint.look.low, paint.look.high) = (Vec2::new(low.x, -high.y), Vec2::new(high.x, -low.y));
        paint.look.corner = course.map_or(Vec2::ZERO, |c| c.layout.corner.into());
        paint.look.cell = course.map_or(1.0, |c| c.layout.cell);
        paint
    }
}

impl Material for Paint {
    fn vertex_shader() -> ShaderRef {
        "embedded://viewer/look.wesl".into()
    }

    fn fragment_shader() -> ShaderRef {
        "embedded://viewer/look.wesl".into()
    }

    fn alpha_mode(&self) -> AlphaMode {
        match self.kind {
            Kind::Glass | Kind::Water => AlphaMode::Premultiplied,
            _ => AlphaMode::Opaque,
        }
    }

    fn specialize(
        _: &MaterialPipeline,
        descriptor: &mut RenderPipelineDescriptor,
        _: &MeshVertexBufferLayoutRef,
        key: MaterialPipelineKey<Self>,
    ) -> Result<(), SpecializedMeshPipelineError> {
        let kind = key.bind_group_data;
        let names: &[&str] = match kind {
            Kind::Solid => &["SOLID"],
            Kind::Eye => &["SOLID", "EYE"],
            Kind::Glass => &["GLASS"],
            Kind::Ground => &["GROUND"],
            Kind::Grass => &["GRASS"],
            Kind::Water => &["WATER"],
            Kind::Sky => &["SKY"],
        };
        let fragment = descriptor.fragment.as_mut().map(|f| &mut f.shader_defs);
        for defs in [Some(&mut descriptor.vertex.shader_defs), fragment].into_iter().flatten() {
            defs.extend(names.iter().map(|&name| name.into()));
        }
        // Clear walls are seen from both sides, blades too, and the sky from inside.
        if matches!(kind, Kind::Glass | Kind::Grass | Kind::Sky) {
            descriptor.primitive.cull_mode = None;
        }
        Ok(())
    }
}

/// The height of the ground and of the water, for the shaders. A single dry point if all is level.
pub fn map(course: Option<&Course>) -> Image {
    let points: Vec<[f32; 2]> = course.map_or(vec![[0.0, -1000.0]], |c| {
        c.heights.iter().zip(&c.water).map(|(&ground, &water)| [ground, water]).collect()
    });
    let (width, height) = course.map_or((1, 1), |c| (c.layout.columns, c.layout.rows));
    Image::new(
        Extent3d { width: width as u32, height: height as u32, depth_or_array_layers: 1 },
        TextureDimension::D2,
        points.iter().flatten().flat_map(|v| v.to_le_bytes()).collect(),
        TextureFormat::Rg32Float,
        RenderAssetUsages::RENDER_WORLD,
    )
}

pub fn plugin(app: &mut App) {
    embedded_asset!(app, "look.wesl");
    app.add_plugins(MaterialPlugin::<Paint>::default());
}
