//! Runtime GLSL -> Vulkan SPIR-V compiler using `naga`.
//!
//! Supports:
//! 1. Precompiled raw SPIR-V binaries (magic `0x07230203`).
//! 2. Native Vulkan GLSL 450 shaders (`layout(set = ..., binding = ...)`).
//! 3. Legacy Usagi/Raylib OpenGL GLSL 330 (`#version 330`) and GLES 100
//!    (`#version 100`) fragment shaders, automatically rewritten into Vulkan
//!    GLSL 450 with `std140` uniform block layout and compiled to SPIR-V on
//!    both Desktop and Android without needing external `glslang` binaries.

use std::collections::HashMap;

pub const SPIRV_MAGIC: u32 = 0x0723_0203;
pub const MAX_USER_UBO_BYTES: usize = 4096;

/// Scalar/vector uniform slot inside the shader's std140 UBO at
/// `layout(set = 0, binding = 1)`.
#[derive(Clone, Copy, Debug)]
pub struct UniformSlot {
    pub index: i32,
    pub offset: usize,
    pub size: usize,
}

/// Output of compiling a fragment shader to Vulkan SPIR-V.
#[derive(Clone, Debug)]
pub struct CompiledFragmentShader {
    pub spirv: Vec<u32>,
    pub uniforms: HashMap<String, UniformSlot>,
    pub ubo_size: usize,
}

pub type CompiledShader = CompiledFragmentShader;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum UniformType {
    Float,
    Int,
    Vec2,
    Vec3,
    Vec4,
}

impl UniformType {
    fn from_glsl(ty: &str) -> Option<Self> {
        match ty {
            "float" => Some(Self::Float),
            "int" | "bool" => Some(Self::Int),
            "vec2" | "ivec2" => Some(Self::Vec2),
            "vec3" | "ivec3" => Some(Self::Vec3),
            "vec4" | "ivec4" => Some(Self::Vec4),
            _ => None,
        }
    }

    fn std140_align(self) -> usize {
        match self {
            Self::Float | Self::Int => 4,
            Self::Vec2 => 8,
            Self::Vec3 | Self::Vec4 => 16,
        }
    }

    fn byte_size(self) -> usize {
        match self {
            Self::Float | Self::Int => 4,
            Self::Vec2 => 8,
            Self::Vec3 => 12,
            Self::Vec4 => 16,
        }
    }

    fn glsl_name(self) -> &'static str {
        match self {
            Self::Float => "float",
            Self::Int => "int",
            Self::Vec2 => "vec2",
            Self::Vec3 => "vec3",
            Self::Vec4 => "vec4",
        }
    }
}

/// Decodes raw little-endian SPIR-V bytes if valid.
pub fn parse_spirv_bytes(bytes: &[u8]) -> Result<Vec<u32>, String> {
    if bytes.len() < 20 || !bytes.len().is_multiple_of(4) {
        return Err("invalid SPIR-V byte length".into());
    }
    let words: Vec<u32> = bytes
        .chunks_exact(4)
        .map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect();
    if words[0] != SPIRV_MAGIC {
        return Err(format!("invalid SPIR-V magic: 0x{:08x}", words[0]));
    }
    Ok(words)
}

pub fn bytes_to_u32_vec(bytes: &[u8]) -> Result<Vec<u32>, String> {
    parse_spirv_bytes(bytes)
}

/// Compiles raw SPIR-V or UTF-8 GLSL vertex shader bytes into Vulkan SPIR-V words.
pub fn compile_vertex_shader(bytes: &[u8]) -> Result<Vec<u32>, String> {
    if bytes.len() >= 4
        && u32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]) == SPIRV_MAGIC
    {
        return parse_spirv_bytes(bytes);
    }
    let src = std::str::from_utf8(bytes)
        .map_err(|e| format!("vertex shader source is not valid UTF-8: {e}"))?;
    compile_glsl_vertex(src)
}

/// Compiles raw SPIR-V or UTF-8 GLSL fragment shader bytes into Vulkan SPIR-V words
/// plus reflected std140 UBO uniform metadata.
pub fn compile_fragment_shader(bytes: &[u8]) -> Result<CompiledShader, String> {
    if bytes.len() >= 4
        && u32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]) == SPIRV_MAGIC
    {
        let spirv = parse_spirv_bytes(bytes)?;
        return Ok(CompiledShader {
            spirv,
            uniforms: HashMap::new(),
            ubo_size: 0,
        });
    }
    let src = std::str::from_utf8(bytes)
        .map_err(|e| format!("fragment shader source is not valid UTF-8: {e}"))?;
    compile_glsl_fragment(src)
}

/// Compiles a custom vertex GLSL source into Vulkan SPIR-V.
pub fn compile_glsl_vertex(src: &str) -> Result<Vec<u32>, String> {
    compile_naga_glsl(src, naga::ShaderStage::Vertex)
}

/// Translates Usagi/Raylib/OpenGL/GLES fragment GLSL into Vulkan GLSL 450 and
/// compiles it to SPIR-V via `naga`.
pub fn compile_glsl_fragment(src: &str) -> Result<CompiledFragmentShader, String> {
    let (vk_glsl, uniforms, ubo_size) = translate_fragment_to_vulkan_450(src);
    let spirv = compile_naga_glsl(&vk_glsl, naga::ShaderStage::Fragment)
        .map_err(|e| format!("{e}\n--- translated Vulkan GLSL 450 ---\n{vk_glsl}"))?;
    Ok(CompiledFragmentShader {
        spirv,
        uniforms,
        ubo_size,
    })
}

fn compile_naga_glsl(src: &str, stage: naga::ShaderStage) -> Result<Vec<u32>, String> {
    let mut frontend = naga::front::glsl::Frontend::default();
    let options = naga::front::glsl::Options::from(stage);
    let module = frontend
        .parse(&options, src)
        .map_err(|errs| format!("GLSL parse error: {errs:?}"))?;

    let mut validator = naga::valid::Validator::new(
        naga::valid::ValidationFlags::all(),
        naga::valid::Capabilities::all(),
    );
    let info = validator
        .validate(&module)
        .map_err(|e| format!("shader validation error: {e}"))?;

    let spv_opts = naga::back::spv::Options {
        lang_version: (1, 0),
        flags: naga::back::spv::WriterFlags::empty(),
        ..Default::default()
    };
    let words = naga::back::spv::write_vec(&module, &info, &spv_opts, None)
        .map_err(|e| format!("SPIR-V codegen error: {e}"))?;
    Ok(words)
}

/// Rewrites OpenGL GLSL 330 / GLES 100 / Vulkan GLSL 450 fragment source into
/// Vulkan-compliant GLSL 450 matching Usagi's pipeline interface:
/// - `layout(location = 0) in vec2 fragTexCoord;`
/// - `layout(location = 1) in vec4 fragColor;`
/// - `layout(set = 0, binding = 0) uniform sampler2D texture0;`
/// - `layout(set = 0, binding = 1, std140) uniform UsagiUniforms { ... } _u;`
/// - `layout(location = 0) out vec4 finalColor;`
fn translate_fragment_to_vulkan_450(src: &str) -> (String, HashMap<String, UniformSlot>, usize) {
    // Strip single-line comments only when scanning declarations; preserve body.
    let mut is_gles100 = false;
    let mut has_explicit_vk_bindings = false;
    for line in src.lines() {
        let t = line.trim();
        if t.starts_with("#version 100") {
            is_gles100 = true;
        }
        if t.contains("layout(") && t.contains("binding") {
            has_explicit_vk_bindings = true;
        }
    }

    if has_explicit_vk_bindings {
        return (src.to_string(), HashMap::new(), 0);
    }

    let mut uniform_decls: Vec<(String, UniformType)> = Vec::new();
    let mut kept_lines: Vec<String> = Vec::new();
    let mut uses_gl_frag_color = false;

    for raw_line in src.lines() {
        let trimmed = raw_line.trim();
        let no_comment = trimmed.split("//").next().unwrap_or("").trim();

        if no_comment.starts_with("#version") {
            continue;
        }
        if no_comment.starts_with("precision ") && no_comment.ends_with(';') {
            continue;
        }

        // Remove legacy interface declarations — we emit Vulkan layout(...) ones cleanly.
        if is_interface_var_decl(no_comment, "fragTexCoord")
            || is_interface_var_decl(no_comment, "fragColor")
            || is_interface_var_decl(no_comment, "finalColor")
            || is_sampler_decl(no_comment, "texture0")
        {
            continue;
        }

        // Collect loose OpenGL uniforms into std140 UBO
        if let Some((ty, names)) = parse_loose_uniform(no_comment) {
            for name in names {
                if !uniform_decls.iter().any(|(n, _)| n == &name) {
                    uniform_decls.push((name, ty));
                }
            }
            continue;
        }

        let mut line = raw_line.to_string();
        if is_gles100 || line.contains("texture2D(") {
            line = line.replace("texture2D(", "texture(");
        }
        if line.contains("gl_FragColor") {
            uses_gl_frag_color = true;
            line = line.replace("gl_FragColor", "finalColor");
        }
        kept_lines.push(line);
    }

    // Build std140 UBO layout
    let mut uniforms = HashMap::new();
    let mut offset = 0usize;
    let mut ubo_fields = String::new();
    for (idx, (name, ty)) in uniform_decls.iter().enumerate() {
        let align = ty.std140_align();
        offset = (offset + align - 1) & !(align - 1);
        let size = ty.byte_size();
        uniforms.insert(
            name.clone(),
            UniformSlot {
                index: idx as i32,
                offset,
                size,
            },
        );
        ubo_fields.push_str(&format!("    {} {};\n", ty.glsl_name(), name));
        offset += size;
    }
    let ubo_size = if offset == 0 {
        0
    } else {
        (offset + 15) & !15
    };

    // Rewrite references to uniform identifiers in kept_lines to `_u.<name>`,
    // and rewrite combined `texture0` to separate `sampler2D(_usagi_tex0, _usagi_smp0)`
    // as required by naga's Vulkan GLSL 450 frontend.
    let mut body = kept_lines.join("\n");
    body = replace_identifier(&body, "texture0", "sampler2D(_usagi_tex0, _usagi_smp0)");
    for (name, _) in &uniform_decls {
        body = replace_identifier(&body, name, &format!("_u.{name}"));
    }
    if uses_gl_frag_color {
        let _ = uses_gl_frag_color;
    }

    let mut out = String::with_capacity(src.len() + 512);
    out.push_str("#version 450\n\n");
    out.push_str("layout(location = 0) in vec2 fragTexCoord;\n");
    out.push_str("layout(location = 1) in vec4 fragColor;\n\n");
    out.push_str("layout(set = 0, binding = 0) uniform texture2D _usagi_tex0;\n");
    out.push_str("layout(set = 0, binding = 1) uniform sampler _usagi_smp0;\n");
    if !uniform_decls.is_empty() {
        out.push_str("layout(set = 0, binding = 2, std140) uniform UsagiUniforms {\n");
        out.push_str(&ubo_fields);
        out.push_str("} _u;\n");
    }
    out.push_str("\nlayout(location = 0) out vec4 finalColor;\n\n");
    out.push_str(&body);
    out.push('\n');

    (out, uniforms, ubo_size)
}

fn is_interface_var_decl(line: &str, var_name: &str) -> bool {
    if !line.ends_with(';') {
        return false;
    }
    let tokens: Vec<&str> = line
        .trim_end_matches(';')
        .split_whitespace()
        .collect();
    if tokens.len() < 3 {
        return false;
    }
    let qual = tokens[0];
    if !matches!(qual, "in" | "out" | "varying") {
        return false;
    }
    tokens.last() == Some(&var_name)
}

fn is_sampler_decl(line: &str, name: &str) -> bool {
    if !line.ends_with(';') {
        return false;
    }
    let tokens: Vec<&str> = line.trim_end_matches(';').split_whitespace().collect();
    tokens.len() >= 3 && tokens[0] == "uniform" && tokens[1] == "sampler2D" && tokens[2] == name
}

fn parse_loose_uniform(line: &str) -> Option<(UniformType, Vec<String>)> {
    if !line.starts_with("uniform ") || !line.ends_with(';') {
        return None;
    }
    let rest = line.strip_prefix("uniform ")?.trim();
    let rest = rest.strip_suffix(';')?.trim();
    let mut parts = rest.splitn(2, char::is_whitespace);
    let ty_str = parts.next()?.trim();
    let names_part = parts.next()?.trim();
    let ty = UniformType::from_glsl(ty_str)?;
    let mut names = Vec::new();
    for item in names_part.split(',') {
        // Strip optional default initializer (e.g. `= 1.0`)
        let ident = item.split('=').next().unwrap_or("").trim();
        if !ident.is_empty() && ident.chars().all(|c| c.is_ascii_alphanumeric() || c == '_') {
            names.push(ident.to_string());
        }
    }
    if names.is_empty() {
        None
    } else {
        Some((ty, names))
    }
}

/// Replaces whole-word occurrences of `ident` in GLSL code (ignoring line comments
/// and member accesses immediately preceded by `.`).
fn replace_identifier(src: &str, ident: &str, replacement: &str) -> String {
    let mut out = String::with_capacity(src.len() + 64);
    for (line_idx, line) in src.lines().enumerate() {
        if line_idx > 0 {
            out.push('\n');
        }
        let (code, comment) = match line.find("//") {
            Some(pos) => (&line[..pos], Some(&line[pos..])),
            None => (line, None),
        };
        let bytes = code.as_bytes();
        let ident_bytes = ident.as_bytes();
        let mut i = 0;
        while i < bytes.len() {
            if i + ident_bytes.len() <= bytes.len() && &bytes[i..i + ident_bytes.len()] == ident_bytes
            {
                let prev_ok = if i == 0 {
                    true
                } else {
                    let p = bytes[i - 1] as char;
                    !is_ident_char(p) && p != '.'
                };
                let next_ok = if i + ident_bytes.len() == bytes.len() {
                    true
                } else {
                    !is_ident_char(bytes[i + ident_bytes.len()] as char)
                };
                if prev_ok && next_ok {
                    out.push_str(replacement);
                    i += ident_bytes.len();
                    continue;
                }
            }
            let ch = code[i..].chars().next().unwrap();
            out.push(ch);
            i += ch.len_utf8();
        }
        if let Some(c) = comment {
            out.push_str(c);
        }
    }
    out
}

#[inline]
fn is_ident_char(c: char) -> bool {
    c.is_ascii_alphanumeric() || c == '_'
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn compiles_usagi_crt_glsl330_to_valid_spirv() {
        let src = r#"
#version 330
in vec2 fragTexCoord;
in vec4 fragColor;
uniform sampler2D texture0;
uniform float u_time;
uniform float u_scanline;
uniform vec2 u_resolution;
out vec4 finalColor;
void main() {
    vec3 col = texture(texture0, fragTexCoord).rgb;
    float scan = sin(fragTexCoord.y * u_resolution.y * 3.14159 * 2.0);
    col *= 1.0 - u_scanline * 0.4 * (0.5 - 0.5 * scan);
    col *= 0.97 + 0.03 * sin(u_time * 6.0);
    finalColor = vec4(col, 1.0);
}
"#;
        let compiled = compile_glsl_fragment(src).expect("crt.fs must compile to SPIR-V");
        assert_eq!(compiled.spirv[0], SPIRV_MAGIC);
        assert_eq!(compiled.uniforms["u_time"].offset, 0);
        assert_eq!(compiled.uniforms["u_scanline"].offset, 4);
        assert_eq!(compiled.uniforms["u_resolution"].offset, 8);
        assert_eq!(compiled.ubo_size, 16);
    }

    #[test]
    fn compiles_gles100_shader_to_valid_spirv() {
        let src = r#"
#version 100
precision mediump float;
varying vec2 fragTexCoord;
varying vec4 fragColor;
uniform sampler2D texture0;
void main() {
    vec4 texel = texture2D(texture0, fragTexCoord);
    gl_FragColor = texel * fragColor;
}
"#;
        let compiled = compile_glsl_fragment(src).expect("gles100 shader must compile to SPIR-V");
        assert_eq!(compiled.spirv[0], SPIRV_MAGIC);
    }

    #[test]
    fn compiles_all_real_usagi_example_shaders_to_vulkan_spirv() {
        let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR"));
        let shader_paths = [
            "examples/notetris/shaders/notetris.fs",
            "examples/notetris/shaders/notetris_es.fs",
            "examples/playdate/shaders/playdate_palette.fs",
            "examples/playdate/shaders/playdate_palette_es.fs",
            "examples/shader/shaders/crt.fs",
            "examples/shader/shaders/crt_es.fs",
            "examples/shader/shaders/gameboy.fs",
            "examples/shader/shaders/gameboy_es.fs",
        ];
        for rel in shader_paths {
            let full = root.join(rel);
            let src = std::fs::read_to_string(&full)
                .unwrap_or_else(|e| panic!("failed reading {rel}: {e}"));
            let compiled = compile_glsl_fragment(&src)
                .unwrap_or_else(|e| panic!("Vulkan SPIR-V compile failed for {rel}: {e}"));
            assert_eq!(
                compiled.spirv[0], SPIRV_MAGIC,
                "{rel} did not produce valid SPIR-V magic"
            );
            assert!(
                compiled.spirv.len() > 20,
                "{rel} produced suspiciously small SPIR-V"
            );
        }
    }
}
