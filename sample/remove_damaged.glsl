#version 430
layout (local_size_x = 16, local_size_y = 16) in;

layout(rg32f, binding = 7) uniform image2D img_damage;
layout(rgba32f, binding = 0) uniform image2D img_pos_vel;
layout(rgba32f, binding = 2) uniform image2D img_stress;
layout(rg32f, binding = 4) uniform image2D img_ext;
layout(rg8, binding = 5) uniform image2D img_masks;
layout(rgba32f, binding = 6) uniform image2D img_att;

// Number of bricks removed while they were at least partially damaged (read and cleared by the interface)
layout(std430, binding = 8) buffer LostBricks { uint lost_count; };

uniform int width; uniform int height; uniform float scalex; uniform float scaley;

void main() {
    ivec2 p = ivec2(gl_GlobalInvocationID.xy);

    if (p.y >= 1 && p.x >= 1 && p.y < height && p.x < width) {
        // Loading stress values for divergence computation

        vec2 damage = imageLoad(img_damage, p).xy; // damage map
        vec4 dep = imageLoad(img_pos_vel, p);// ux uy vx vy
        vec4 stress = imageLoad(img_stress, p);//sxx ...

        vec2 final_pos = dep.xy;
        final_pos.x *= scalex;
        final_pos.y *= scaley;

        final_pos.x += p.y;//x and y inversion because... idk
        final_pos.y += p.x;

        vec2 masks = imageLoad(img_masks, p).xy;
        vec2 ext = imageLoad(img_ext, p).xy;
        vec4 f_att = imageLoad(img_att, p);

        // Remove solid if damaged or out of screen
        if ((damage.y > 1 || final_pos.x < 1 || final_pos.y <1
            || final_pos.x > height || final_pos.y > width) && masks.y > 0.5) {



            // A brick that disappears with some damage counts (the initial solid starts with a tiny damage)
            if (damage.y > 0.0) {
                atomicAdd(lost_count, 1u);
            }

            // Solid and solid not uimp 0
            masks.x = 0;
            masks.y = 0;

            // Position and speed 0
            dep.x = 0.0;
            dep.y = 0.0;
            dep.z = 0.0;
            dep.w = 0.0;

            // External forces 0
            ext.x = 0.0;
            ext.y = 0.0;

            f_att.x = 0.0;
            f_att.y = 0.0;
            f_att.z = 0.0;
            f_att.w = 0.0;

            // Reset damage
            damage.x = 0.0;
            damage.y = 0.0;

            // Reset stress
            stress.x = 0.0;
            stress.y = 0.0;
            stress.z = 0.0;
            stress.w = 0.0;
        }
        imageStore(img_pos_vel, p, dep);
        imageStore(img_masks, p, vec4(masks, 0, 0));
        imageStore(img_ext, p, vec4(ext, 0.0, 0.0));
        imageStore(img_damage, p, vec4(damage, 0.0, 0.0));
        imageStore(img_stress, p, stress);
        imageStore(img_att, p, f_att);

    }
}