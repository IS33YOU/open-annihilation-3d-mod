// SPDX-FileCopyrightText: The Open Annihilation Authors; see COPYRIGHT
// SPDX-License-Identifier: GPL-3.0-only

// The live renderer's scene, fragment stage (renderer_live_gpu.cpp): the
// atlas's terrain levels, the water's art moved by its fine ripples,
// sprites and models, the water's shore and underwater light, lit and
// blended. tools/make_live_shaders.py
// compiles it for every graphics interface the renderer draws with.
#version 450

// The atlas places are taken at the pixel's centre, so that each sample's
// own follows from them; the light and colours at a point the triangle
// covers (centroid), so that a multisampled pixel on its edge takes none
// from past it.
layout(location = 0) in vec2 in_uv;
layout(location = 1) centroid in vec2 in_attenuation;
layout(location = 2) centroid in vec3 in_emission;
layout(location = 3) in vec3 in_terrain;
layout(location = 4) centroid in vec2 in_terrain_fog;
layout(location = 5) centroid in vec3 in_world;
layout(location = 6) centroid in vec3 in_modulation;
layout(location = 7) flat in uint in_model_flags;

// The atlas, read by its nearest texel and filtered.
layout(set = 2, binding = 0) uniform sampler2D atlas_nearest;
layout(set = 2, binding = 1) uniform sampler2D atlas_linear;

// The vertex stage's block, as renderer_live_gpu.cpp fills it.
layout(set = 3, binding = 0, std140) uniform Camera {
    vec4 horizontal;
    vec4 vertical;
    vec4 depth;
    vec4 viewport;
    vec4 water;
    vec4 water_scene;
    vec4 water_wind;
    vec4 water_drift;
    vec4 appearance0;
    vec4 appearance1;
    vec4 appearance2;
    vec4 appearance3;
    vec4 appearance4;
    vec4 appearance5;
}
camera;

layout(location = 0) out vec4 out_colour;

// Where a multisampled pixel's four samples lie in it, in the order of the
// coverage mask's bits: the standard places every graphics interface uses.
const vec2 sample_positions[4] =
    vec2[4](vec2(0.375, 0.125), vec2(0.875, 0.375), vec2(0.125, 0.625), vec2(0.625, 0.875));

// Mip levels occupy vertically stacked squares in a chain as wide as its
// most detailed level and twice as tall: 32 pixels wide for a tile in full,
// 16, 8 or 4 for one the frame packed smaller.
vec4 terrain_level(vec2 origin, vec2 local, uint mip, float base_size) {
    const float size = base_size / float(1u << mip);
    const float offset = mip == 0u ? 0.0 : 2.0 * base_size - 2.0 * size;
    const vec2 position =
        origin + vec2(0.0, offset) + clamp(local / float(1u << mip), vec2(0.5), vec2(size - 0.5));
    return texture(atlas_linear, position / vec2(textureSize(atlas_linear, 0)));
}

// Texture filtering (renderer_live_gpu.hpp, Context::ground_anisotropy and
// Context::smoothed_texels): appearance4.w is the most samples a ground
// level takes along the long side of a slanted pixel's footprint, 1 for one
// sample as the classic picture takes; appearance5.w is 1 where art drawn
// larger than a pixel, the ground's and the textures of the units the card
// keeps, has its texel edges and stepped diagonals smoothed, 0 for its
// nearest texel.

// Whether two of the art's texels are the same shade, near enough that a
// stepped edge between them and a third is one edge: both clear or both
// covered, within a small step of brightness and of each channel.
bool alike(vec4 first, vec4 second) {
    const vec3 apart = abs(first.rgb - second.rgb);
    return abs(first.a - second.a) < 0.5 && dot(apart, vec3(0.299, 0.587, 0.114)) < 0.06 &&
           max(apart.r, max(apart.g, apart.b)) < 0.16;
}

// The atlas's art at a point, in atlas texels, drawn larger than its texels:
// each texel keeps its colour across its middle and blends into its
// neighbours only over the last pixel at its edges, so the art stays crisp
// at any size without stair-stepping; where two neighbours of the same
// colour meet across a texel's corner and the texel does not continue their
// line, the corner is cut along the diagonal, so that stepped slopes of the
// art read as the straight edges they draw. Texels are taken from the cells
// low to high alone, the art's own, a neighbour past them as the nearest of
// them. span is the texels a pixel covers, at most 1. The colour is
// premultiplied, as the atlas holds it.
vec4 art_smoothed(vec2 point, vec2 low, vec2 high, vec2 atlas_size, float span) {
    const vec2 cell = floor(point);
    const vec2 within = point - cell - 0.5;
    const vec2 toward = vec2(within.x < 0.0 ? -1.0 : 1.0, within.y < 0.0 ? -1.0 : 1.0);
    // The texel, its neighbours across and down towards the point and the
    // one between them, and its neighbours away from the point, taken in
    // one loop to keep the stage within its size.
    const vec2 offsets[6] = vec2[6](vec2(0.0), vec2(toward.x, 0.0), vec2(0.0, toward.y), toward,
                                    vec2(-toward.x, 0.0), vec2(0.0, -toward.y));
    vec4 texels[6];
    for (int texel = 0; texel < 6; ++texel)
        texels[texel] = textureLod(
            atlas_nearest, (clamp(cell + offsets[texel], low, high) + 0.5) / atlas_size, 0.0
        );
    const vec4 centre = texels[0];
    const vec4 across = texels[1];
    const vec4 down = texels[2];
    const vec4 corner = texels[3];
    const vec4 behind_across = texels[4];
    const vec4 behind_down = texels[5];
    const float width = max(span, 0.001);
    // Half of a neighbour at the texel's edge, none a pixel inside it.
    const vec2 edge = clamp(0.5 - (0.5 - abs(within)) / width, vec2(0.0), vec2(0.5));
    vec4 colour = mix(mix(centre, across, edge.x), mix(down, corner, edge.x), edge.y);
    if (alike(across, down) && !alike(centre, across) && !alike(down, behind_across) &&
        !alike(across, behind_down)) {
        // How far past the diagonal through the middles of the texel's two
        // near edges the point lies, smoothed over a pixel.
        const float past = abs(within.x) + abs(within.y) - 0.5;
        const float cut = clamp(past / width + 0.5, 0.0, 1.0);
        colour = mix(colour, 0.5 * (across + down), cut);
    }
    return colour;
}

// A tile's most detailed level at a point of its art, smoothed
// (art_smoothed) within the tile.
vec4 terrain_smoothed(vec2 origin, vec2 art, float base_size, vec2 atlas_size, float span) {
    const vec2 point = origin + clamp(art, vec2(0.0), vec2(base_size - 0.001));
    return art_smoothed(point, origin, origin + vec2(base_size - 1.0), atlas_size, span);
}

// A tile's most detailed level by its nearest texel at a point of its art,
// held within the tile, or smoothed (terrain_smoothed) where the frame asks.
vec4 terrain_texel(vec2 origin, vec2 art, float base_size, vec2 atlas_size, float span) {
    if (camera.appearance5.w > 0.5)
        return terrain_smoothed(origin, art, base_size, atlas_size, span);
    const vec2 position = origin + clamp(art, vec2(0.5), vec2(base_size - 0.5));
    return textureLod(atlas_nearest, position / atlas_size, 0.0);
}

// The mean of a tile's most detailed level at the samples a multisampled
// pixel's triangle covers, each at its own point of the art, as a
// supersampled picture takes it. art_x and art_y are how far the art moves
// from one pixel to the next.
// Without multisampling, which only smoothing (terrain_smoothed) asks of
// it, the pixel's one sample is at its centre.
vec4 terrain_texels(vec2 origin, vec2 art, vec2 art_x, vec2 art_y, float base_size,
                    vec2 atlas_size, bool multisampled) {
    vec4 sum = vec4(0.0);
    float covered = 0.0;
    const float span = max(length(art_x), length(art_y));
    const int sample_count = multisampled ? 4 : 1;
    for (int sample_index = 0; sample_index < sample_count; ++sample_index) {
        if (multisampled && (gl_SampleMaskIn[0] & (1 << sample_index)) == 0)
            continue;
        const vec2 offset = multisampled ? sample_positions[sample_index] - 0.5 : vec2(0.0);
        sum += terrain_texel(origin, art + art_x * offset.x + art_y * offset.y, base_size,
                             atlas_size, span);
        covered += 1.0;
    }
    return covered > 0.0 ? sum / covered : vec4(0.0);
}

// A tile's art drawn smaller than its texels, between its two levels nearest
// the pixel's footprint, as the classic picture takes it. Where the frame
// allows more than one sample and the footprint is slanted, longer one way
// across the art than the other, the level is chosen for its short side and
// that many samples are taken along its long side, up to the frame's most,
// so that ground seen at a low angle keeps its detail rather than blurring.
// step_x and step_y are how far the art moves from one pixel to the next,
// in texels of the tile's most detailed level.
vec4 terrain_minified(vec2 origin, vec2 art, vec2 step_x, vec2 step_y, float base_size,
                      uint top_level) {
    const float along_x = length(step_x);
    const float along_y = length(step_y);
    const float longest = max(along_x, along_y);
    const float shortest = max(min(along_x, along_y), 0.0001);
    const float samples = clamp(ceil(longest / shortest), 1.0, max(camera.appearance4.w, 1.0));
    const float lod = clamp(log2(max(longest / samples, 1.0)), 0.0, float(top_level));
    const uint lower = uint(floor(lod));
    const uint upper = min(lower + 1u, top_level);
    const vec2 axis = along_x >= along_y ? step_x : step_y;
    vec4 sum = vec4(0.0);
    for (int sample_index = 0; sample_index < 16; ++sample_index) {
        if (float(sample_index) >= samples)
            break;
        const vec2 at = art + axis * ((float(sample_index) + 0.5) / samples - 0.5);
        sum += mix(terrain_level(origin, at, lower, base_size),
                   terrain_level(origin, at, upper, base_size), fract(lod));
    }
    return sum / samples;
}

// The atlas texels a pixel covers, at most, where it draws a unit's
// texture: main() sets it before taking any, for Texture filtering's
// smoothing.
float texel_span = 1.0;

// A sprite's, model's, effect's or map feature's colour at a place in the
// atlas, and at its grey image's place for a feature, straight rather than
// premultiplied, with its coverage in alpha.
vec4 atlas_colour(vec2 uv, vec2 grey_uv) {
    vec4 colour;
    if (in_terrain.z == -6.0 || in_terrain.z == -7.0) {
        // Map scenery. Nearest for a feature's own pixels, filtered when the
        // frame asks for it. Where the ground is grey the same grey image is
        // mixed in; the frame is not tinted as a unit under the water.
        if (in_terrain.z == -7.0) {
            colour = textureLod(atlas_linear, uv, 0.0);
            if (colour.a > 0.0)
                colour.rgb /= colour.a;
            if (in_terrain_fog.y > 0.0) {
                vec4 grey = textureLod(atlas_linear, grey_uv, 0.0);
                if (grey.a > 0.0)
                    grey.rgb /= grey.a;
                colour = mix(colour, grey, in_terrain_fog.y);
            }
        } else {
            colour = textureLod(atlas_nearest, uv, 0.0);
            if (in_terrain_fog.y > 0.0) {
                vec4 grey = textureLod(atlas_nearest, grey_uv, 0.0);
                colour = mix(colour, grey, in_terrain_fog.y);
            }
        }
    } else if (in_terrain.z < 0.0) {
        colour = textureLod(atlas_linear, uv, 0.0);
        // Atlas coverage is binary; filtering it gives premultiplied RGB. The
        // pipeline uses straight alpha, so recover the colour before applying
        // vertex opacity.
        if (colour.a > 0.0)
            colour.rgb /= colour.a;
    } else {
        colour = textureLod(atlas_nearest, uv, 0.0);
    }
    return colour;
}

// A unit's texture the card keeps at a place in the atlas, drawn larger than
// its texels: smoothed (art_smoothed) within the texture, whose first and
// last texels' places its vertex stage gives (live_model_vertex.glsl), and
// straight rather than premultiplied, with its coverage in alpha.
vec4 unit_smoothed(vec2 uv) {
    const vec2 atlas_size = vec2(textureSize(atlas_nearest, 0));
    vec4 colour = art_smoothed(uv * atlas_size, floor(in_terrain.xy * atlas_size),
                               floor(in_terrain_fog * atlas_size), atlas_size, texel_span);
    if (colour.a > 0.0)
        colour.rgb /= colour.a;
    return colour;
}

// Water ripples' fine ripples (renderer_water_surface.hpp's art_waves),
// as the vertex stage's swells: heading, wavelength, speed and amplitude.
const vec4 water_ripples[2] = vec4[2](vec4(0.37, 29.0, 1.35, 0.6), vec4(-0.82, 23.0, 1.1, 0.45));

// How far the fine ripples move the water's art at a point under the
// water, in texels: the vertex stage moves the ground by the swells, which
// its corners are too far apart for.
vec2 water_fine_offset(vec3 world) {
    const float depth = camera.water_scene.x - world.y;
    const float strength = camera.water.x * camera.water_scene.z * camera.water_scene.w *
                           camera.water_wind.z * smoothstep(0.0, 12.0, depth);
    if (depth <= 0.0 || strength <= 0.0)
        return vec2(0.0);
    const vec2 flow = camera.water_wind.xy;
    const vec2 point = vec2(world.x, world.z + depth * 0.5);
    vec2 offset = vec2(0.0);
    for (int wave = 0; wave < 2; ++wave) {
        const vec4 ripple = water_ripples[wave];
        const vec2 heading = vec2(flow.x * cos(ripple.x) - flow.y * sin(ripple.x),
                                  flow.x * sin(ripple.x) + flow.y * cos(ripple.x));
        const float travel = dot(heading, point - camera.water_drift.xy * ripple.z);
        offset += heading * ripple.w * sin(travel * 6.283185307 / ripple.y);
    }
    return offset * strength;
}

void main() {
    const uint model_cull_back_faces = 1u;
    if ((in_model_flags & model_cull_back_faces) != 0u && !gl_FrontFacing)
        discard;
    vec4 colour;
    const float time = camera.water_scene.y;
    const float detail = camera.water_scene.z;
    const vec2 atlas_size = vec2(textureSize(atlas_nearest, 0));
    // The card's samples a pixel: above one, a sample the material leaves
    // clear is left out of the coverage, as a supersampled picture's
    // sample is.
    const bool multisampled = camera.viewport.w > 1.0;
    int coverage = -1;
    // How far the atlas places move from one pixel to the next, for each
    // sample's own.
    const vec2 uv_x = dFdx(in_uv);
    const vec2 uv_y = dFdy(in_uv);
    const vec2 grey_x = dFdx(in_terrain.xy);
    const vec2 grey_y = dFdy(in_terrain.xy);
    texel_span = max(length(uv_x * atlas_size), length(uv_y * atlas_size));
    // A unit the card keeps, its texture drawn larger than its texels, which
    // Texture filtering smooths: its vertex stage gives its texture's first
    // and last texels' places in place of the ground's.
    const bool unit_smoothing = camera.appearance5.w > 0.5 && in_terrain.z == 0.0 &&
                                in_terrain_fog.x > in_terrain.x &&
                                in_terrain_fog.y > in_terrain.y && texel_span < 1.0;
    if (in_terrain.z == -4.0) {
        colour = vec4(0.66, 0.85, 0.92, 1.0);
    } else if (in_terrain.z == -2.0) {
        // Coastal waves' foam, as renderer_water_surface.hpp's foam_cover
        // and foam_alpha give it: a wash along the shore and two trains of
        // crests running in to it, gentler on sheltered water.
        const float depth = in_terrain.x;
        const float shore = (1.0 - smoothstep(3.0, 24.0, depth)) * smoothstep(0.0, 1.0, depth);
        const float crest = 0.5 + 0.5 * sin(depth * 0.8 + time * 1.2);
        const float following = 0.5 + 0.5 * sin(depth * 0.55 + time * 0.9 + 1.4);
        const float cover =
            depth < 24.0 ? shore * (0.3 + 0.7 * (0.65 * crest * crest * crest +
                                                 0.35 * following * following * following))
                         : 0.0;
        const float shelter = 0.35 + 0.65 * clamp(in_terrain.y, 0.0, 1.0);
        const float foam = min(
            0.85,
            camera.water.y * shelter * (0.12 + 0.88 * camera.water_wind.z) * cover
        );
        const float visibility = in_attenuation.x;
        // White here: the vertex's material colour below gives the foam the
        // colour of the ground beneath it.
        colour = vec4(vec3(1.0), foam * visibility * detail);
    } else if (in_terrain.z > 0.0) {
        // The tile's pixels in its most detailed level: 32, or fewer where
        // the frame packed it smaller, its levels counted from there.
        const float base_size = in_terrain.z;
        const uint top_level = uint(findMSB(uint(base_size)));
        const vec2 local = in_uv * atlas_size - in_terrain.xy;
        const float footprint =
            max(length(dFdx(local)), length(dFdy(local))) * camera.viewport.z;
        const float lod = clamp(log2(max(footprint, 1.0)), 0.0, float(top_level));
        const uint lower = uint(floor(lod));
        const uint upper = min(lower + 1u, top_level);
        // The art the fine ripples move here, within its own tile.
        const vec2 art = local - water_fine_offset(in_world) * (base_size / 32.0);
        // Multisampled, each texel larger than a pixel is taken at the
        // samples, so that its edges are smoothed as a supersampled
        // picture's are.
        const vec2 art_x = uv_x * atlas_size;
        const vec2 art_y = uv_y * atlas_size;
        // Texture filtering's samples along a slanted footprint, and its
        // smoothing of art larger than a pixel; neither leaves the classic
        // picture's arithmetic.
        const bool slanted = camera.appearance4.w > 1.0;
        const bool smoothed = camera.appearance5.w > 0.5;
        const vec2 step_x = dFdx(local) * camera.viewport.z;
        const vec2 step_y = dFdy(local) * camera.viewport.z;
        // The tile's colours, then its greyed ones beside them where the
        // ground is out of sight, each taken alike from its own place: one
        // body of code for both, which keeps the stage within its size.
        vec4 variants[2];
        const int variant_count = in_terrain_fog.y > 0.0 ? 2 : 1;
        for (int variant = 0; variant < variant_count; ++variant) {
            const vec2 origin = in_terrain.xy + vec2(variant == 0 ? 0.0 : base_size, 0.0);
            vec4 taken;
            if (footprint <= 1.0 && (multisampled || smoothed)) {
                taken = terrain_texels(origin, art, art_x, art_y, base_size, atlas_size,
                                       multisampled);
            } else if (footprint <= 1.0) {
                const vec2 position = origin + clamp(art, vec2(0.5), vec2(base_size - 0.5));
                taken = texture(atlas_nearest, position / atlas_size);
            } else if (slanted) {
                taken = terrain_minified(origin, art, step_x, step_y, base_size, top_level);
            } else {
                taken = mix(
                    terrain_level(origin, art, lower, base_size),
                    terrain_level(origin, art, upper, base_size),
                    fract(lod)
                );
            }
            variants[variant] = taken;
        }
        colour = variants[0];
        if (variant_count == 2)
            colour = mix(colour, variants[1], in_terrain_fog.y);
    } else if (multisampled || unit_smoothing) {
        // Each sample the triangle covers takes the atlas at its own place,
        // as a supersampled picture's would: a keyed edge across the pixel
        // is smoothed as a triangle's is, the pixel's texels are averaged,
        // and no sample takes a texel from past the triangle. The samples
        // the material leaves clear take nothing.
        vec4 sum = vec4(0.0);
        coverage = 0;
        // A unit's smoothed texture without multisampling takes its one
        // sample at the pixel's centre.
        const int sample_count = multisampled ? 4 : 1;
        for (int sample_index = 0; sample_index < sample_count; ++sample_index) {
            if (multisampled && (gl_SampleMaskIn[0] & (1 << sample_index)) == 0)
                continue;
            const vec2 offset = multisampled ? sample_positions[sample_index] - 0.5 : vec2(0.0);
            const vec2 uv = in_uv + uv_x * offset.x + uv_y * offset.y;
            const vec4 taken =
                unit_smoothing
                    ? unit_smoothed(uv)
                    : atlas_colour(uv, in_terrain.xy + grey_x * offset.x + grey_y * offset.y);
            if (taken.a > 0.0) {
                coverage |= 1 << sample_index;
                sum += vec4(taken.rgb * taken.a, taken.a);
            }
        }
        if (coverage == 0)
            discard;
        colour = vec4(sum.rgb / sum.a, sum.a / float(bitCount(coverage)));
        if (!multisampled)
            coverage = -1;
    } else {
        colour = atlas_colour(in_uv, in_terrain.xy);
    }
    const float brightness =
        in_terrain.z == -2.0
            ? 1.0
            : (in_terrain.z > 0.0 || in_terrain.z == -6.0 || in_terrain.z == -7.0
                   ? in_terrain_fog.x
                   : in_attenuation.x);
    colour.rgb = colour.rgb * in_modulation * brightness + in_emission;
    // Optical underwater billboards share their event depth across the
    // complete sprite. Physical models retain their actual per-fragment
    // water intersection.
    const float depth =
        in_terrain.z == -5.0 ? in_terrain.x : camera.water_scene.x - in_world.y;
    if (depth > 0.5 && in_terrain.z != -2.0 && in_terrain.z != -3.0 && in_terrain.z != -6.0 &&
        in_terrain.z != -7.0 && camera.water.z > 0.0 && detail > 0.0) {
        const float shallow = 1.0 - smoothstep(
                                        camera.appearance3.z,
                                        camera.appearance3.z + camera.appearance3.w,
                                        depth
                                    );
        // Fine, restrained seabed patterns sit beneath the map's baked water
        // art. Submerged objects retain stronger highlights so their depth
        // remains legible.
        const bool on_terrain = in_terrain.z > 0.0;
        const float frequency = on_terrain ? 3.0 : 1.0;
        const float wave = sin(
            in_world.x * 0.11 * frequency + time * 0.9 +
            sin(in_world.z * 0.07 * frequency - time * 0.5) * 1.6
        );
        const float crossing = sin(
            in_world.z * 0.1 * frequency - time * 0.7 +
            sin(in_world.x * 0.065 * frequency + time * 0.4)
        );
        const float caustic = smoothstep(0.45, 0.96, max(wave, crossing));
        const float intensity =
            camera.water.z * detail * smoothstep(0.5, camera.appearance0.x, depth);
        if (in_terrain.z <= 0.0) {
            const float depth_fraction = clamp(depth / camera.appearance0.y, 0.0, 1.0);
            const float tint = clamp(
                (camera.appearance0.z + camera.appearance0.w * depth_fraction) * intensity,
                0.0,
                camera.appearance1.w
            );
            colour.rgb = mix(colour.rgb, colour.rgb * camera.appearance1.xyz, tint);
            colour.rgb *= 1.0 - min(
                                    camera.appearance2.z,
                                    (camera.appearance2.x + camera.appearance2.y * depth_fraction) *
                                        intensity
                                );
        }
        const float modulation = on_terrain ? caustic * 0.06 - 0.01
                                            : caustic * camera.appearance3.x + camera.appearance3.y;
        colour.rgb *= 1.0 + modulation * intensity * shallow;
    }
    // Actual interpolated surface intersection, confined to covered model
    // fragments. Geometry stays fixed so crossing triangles cannot displace
    // their dry portion.
    if (depth > 0.0 && depth < camera.appearance4.y && in_terrain.z <= 0.0 &&
        in_terrain.z >= -1.0 && camera.water.z > 0.0 && detail > 0.0) {
        const float rim = depth < camera.appearance4.x
                              ? depth / camera.appearance4.x
                              : (camera.appearance4.y - depth) /
                                    (camera.appearance4.y - camera.appearance4.x);
        colour.rgb = mix(
            colour.rgb,
            camera.appearance5.xyz * brightness,
            clamp(rim * camera.water.z * detail * camera.appearance4.z, 0.0, 0.48)
        );
    }
    if (in_terrain.z == -3.0) {
        const float bands = 0.82 + 0.18 * sin(in_world.z * 0.35 + time * 1.5);
        colour.a *= bands * smoothstep(0.0, 2.0, in_terrain.x);
    }
    colour.a *= in_attenuation.y;
    if (colour.a == 0.0)
        discard;
    gl_SampleMask[0] = coverage;
    out_colour = colour;
}
