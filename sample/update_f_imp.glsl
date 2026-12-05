#version 430
layout (local_size_x = 16, local_size_y = 16) in;

layout(rgba32f, binding = 0) uniform image2D img_pos_vel;
layout(rgba32f, binding = 6) uniform image2D img_att;
layout(rg32f, binding = 4) uniform image2D img_ext;

layout(rg8, binding = 5) uniform image2D img_masks; // solid matrix

uniform int width; uniform int height;

//variables for transient forces
uniform float transient_force_active;
uniform float f_transient_mag;
uniform float omega_t;

//Variables for the character weight
uniform float character_weight; // force (same unit and sign convention as gravity fx: >0 = pulled towards +x)
uniform int u_char_active;      // 1 when the weight must be applied
uniform int u_char_col;         // cell where the character stands
uniform int u_char_row;

//Variables for attractor computation
uniform float lm;
uniform float u_mouse_active;
uniform float u_mouse_col; // mouse position
uniform float u_mouse_row; //
uniform float u_f_attract;

void main() {
    ivec2 p = ivec2(gl_GlobalInvocationID.xy);

    // Do not compute if outside of physical image
    if (p.x >= width || p.y >= height) {
        return;
    }

    vec2 solid = imageLoad(img_masks, p).xy;
    if (solid.y >0.0) {

        //Update external forces with attractor
        vec4 att = imageLoad(img_att, p);
        vec2 f_att = att.xy;// previous attractor forces
        vec2 f_transient = vec2(0.0, att.w);// previous transient forces (the x component is always 0)
        float f_char_prev = att.z;// previous character weight force (stored in the free z channel)
        vec2 f_ext = imageLoad(img_ext, p).xy;// external forces
        vec4 pv = imageLoad(img_pos_vel, p);// position and velocities

        // attrator forces
        if (u_mouse_active > 0.0) {
            // Deformed coordinates
            float def_col = float(p.x) + pv.y / lm;
            float def_row = float(p.y) + pv.x / lm;

            // distance from mouse cursor
            float dx_col = u_mouse_col - def_col;
            float dy_row = u_mouse_row - def_row;

            float dist = sqrt(dx_col * dx_col + dy_row * dy_row) + 1.0;
            float f_mag = u_f_attract / dist;

            f_ext.x -= f_att.x;
            f_ext.y -= f_att.y;
            f_att.x = -(f_mag * dy_row / dist);
            f_att.y = -(f_mag * dx_col / dist);
            f_ext.x += f_att.x;
            f_ext.y += f_att.y;
        }
        else {
            f_ext.x -= f_att.x;
            f_ext.y -= f_att.y;
            f_att.x = 0.0;
            f_att.y = 0.0;
        }

        // transient forces
        if (transient_force_active > 0.5) {
            f_ext.x -= f_transient.x;
            f_ext.y -= f_transient.y;
            f_transient.x = 0;
            f_transient.y = max(0.0,f_transient_mag * sin(omega_t));
            f_ext.x += f_transient.x;
            f_ext.y += f_transient.y;
        }

        // character weight: constant force on the cell where the character stands.
        // Same sign convention as gravity (f_ext.x = - force along +x, see toggle_gravity.glsl).
        float f_char = 0.0;
        if (u_char_active > 0 && p.x == u_char_col && p.y == u_char_row) {
            f_char = -character_weight;
        }
        f_ext.x += f_char - f_char_prev;

        //Writing the results into buffer
        imageStore(img_att, p, vec4(f_att, f_char, f_transient.y));
        imageStore(img_ext, p, vec4(f_ext, 0.0, 0.0));
    }
}