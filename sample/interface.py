import os
import re
import yaml
import gc
from sample.core import conv,ElasticProblem
import numpy as np
# import matplotlib.pyplot as plt
# from scipy.interpolate import griddata, interpn
# from line_profiler import profile
# from scipy.ndimage import map_coordinates
import moderngl
from os.path import join
from .core import get_resource_path

# --- ImGui interface import ---
import imgui
from imgui.integrations.pygame import PygameRenderer
import pygame
from OpenGL.GL import glBindVertexArray, glUseProgram, glBindBuffer, GL_ARRAY_BUFFER, glBindSampler, glActiveTexture, GL_TEXTURE0

class ExplicitAnimation:
    """
    Animation based on matplotlib. Useful to run and live plot an explicit computation.
    Not useful for gaming as matplotlib is too slow.
    :param elas: ElasticProblem class object from sample.core, with is_explicit=True
    :**kwarg nstep : number of explicit simulation steps
    :**kwarg plot_interval : update animation plot every plot_interval steps
    :**kwarg upscale_factor : ratio btw simulation resolution and plot resolution
    :**kwarg probe_fields : list of str, names of the fiels of "elas" to be stored at each time step
    : at point probe_ix,probe_iy
    :**kwarg probe_ix : list of int : x position of points where the fields are stored
    :**kwarg probe_iy : list of int : y position ...
    :**kwarg x_dec : float : x position difference btw the simulation grid and the plot grid
    : (e.g : if the plot field is computed on x_edge, x_dec = 0.5
    :**kwarg y_dec : float : y position difference...
    :**kwarg min_scale : minimum value of the color scale in the plot
    :**kwarg max_scale : maximum value of the color scale in the plot
    :**kwarg pause : time in seconds of pause after each frame drawing. Useful if simulation is too fast
    :**kwarg plot_field : name of the field of "elas" to be plotted
    """
    def __init__(self,elas, **kwargs):

        self.nstep = kwargs.get('nstep', 1000)
        self.plot_interval = kwargs.get('plot_interval', 50)
        self.upscale_factor = kwargs.get('upscale_factor', 5)
        self.probe_fields = kwargs.get('probe_fields', ['u_x', ])
        self.probe_ix = kwargs.get('probe_ix', [0.0, ])
        self.probe_iy = kwargs.get('probe_iy', [0.0, ])

        self.probe_vals = {}
        for (field, i, j) in zip(self.probe_fields, self.probe_ix, self.probe_iy):
            self.probe_vals[field + str(i) + '_' + str(j)] = [getattr(elas, field)[i, j], ]

        self.iplot = [0, ]
        self.elas = elas
        self.nx = elas.solid.shape[0]
        self.ny = elas.solid.shape[1]

        self.x = np.arange(self.nx) - (self.nx - 1) / 2
        self.y = np.arange(self.ny) - (self.ny - 1) / 2

        self.x_dec = kwargs.get("x_dec", 0)
        self.y_dec = kwargs.get("y_dec", 0)
        self.min_scale = kwargs.get("min_scale", 0)
        self.max_scale = kwargs.get("max_scale", 1)
        self.pause = kwargs.get("pause", 1 / 100)
        self.plot_field = kwargs.get('plot_field', 'ux')

    def animate(self):
        xplot = (np.arange(self.upscale_factor * self.nx) - (self.upscale_factor * self.nx - 1) / 2) / self.upscale_factor
        yplot = (np.arange(self.upscale_factor * self.ny) - (self.upscale_factor * self.ny - 1) / 2) / self.upscale_factor
        gridyplot, gridxplot = np.meshgrid(yplot, xplot)
        solidplot = interpn((self.x, self.y), self.elas.solid, (gridxplot, gridyplot), method='nearest', bounds_error=False,
                            fill_value=False)
        solidplot = solidplot.astype(bool)
        solidplot_norm = interpn((self.x, self.y), self.elas.solid, (gridxplot, gridyplot), method='linear', bounds_error=False,
                                 fill_value=0)
        solidplot_norm[solidplot_norm == 0] = 0.00001
        solidplot_def = solidplot.copy()
        smooth_filter = np.array([[1, 1, 1], [1, 0, 1], [1, 1, 1]]) / 8
        # maybe custom made interpn using thiese filters could be faster
        # filter_plot_small = np.ones((int(self.upscale_factor), int(self.upscale_factor)))
        # filter_plot_big = np.ones((int(2*self.upscale_factor -1), int(2*self.upscale_factor -1)))
        # starting by setting u only on known points... and not forgetting norm

        if self.plot_interval <= self.nstep:
            fig, ax = plt.subplots(1, 1)
            t = ax.text(-0.1, 0, '0')
            im = ax.imshow(0 * gridxplot, vmin=self.min_scale, vmax=self.max_scale)
            for i in range(0, self.nstep):
                self.elas.explicit_step()
                if np.mod(i, self.plot_interval) == 0:
                    self.elas.get_results()
                    z = np.zeros(gridxplot.shape)
                    if self.plot_field == 'VM_stress':
                        self.elas.VM_stress = self.elas.calc_VM_stress()

                    # Interpolate u on big grid
                    ux_plot = interpn((self.x, self.y), self.elas.ux, (gridxplot, gridyplot), method='linear', bounds_error=False,
                                      fill_value=0) / solidplot_norm
                    uy_plot = interpn((self.x, self.y), self.elas.uy, (gridxplot, gridyplot), method='linear',
                                      bounds_error=False,
                                      fill_value=0) / solidplot_norm
                    out_plot = interpn((self.x + self.x_dec, self.y + self.y_dec), getattr(self.elas, self.plot_field),
                                       (gridxplot, gridyplot), method='linear',
                                       bounds_error=False, fill_value=0) / solidplot_norm
                    # y+0.5 because stress are not computed on the same grid as displacements !

                    # interpolate solid position with displacement
                    gridxx = gridxplot[solidplot] + ux_plot[solidplot]
                    gridyy = gridyplot[solidplot] + uy_plot[solidplot]
                    xi_solid = interpn((xplot, yplot), gridxplot, (gridxx, gridyy), method='nearest')
                    yi_solid = interpn((xplot, yplot), gridyplot, (gridxx, gridyy), method='nearest')
                    xi_solid *= self.upscale_factor
                    yi_solid *= self.upscale_factor
                    xi_solid += (self.upscale_factor * self.nx - 1) / 2
                    yi_solid += (self.upscale_factor * self.ny - 1) / 2
                    xi_solid = xi_solid.astype(int)
                    yi_solid = yi_solid.astype(int)

                    solidplot_def[:] = False
                    solidplot_def[
                        xi_solid, yi_solid] = True  # ! the same value may appear more than once in xi_solid,yi_solid
                    z[xi_solid, yi_solid] = out_plot[solidplot]
                    zsmooth = conv(z, smooth_filter)
                    z[np.bitwise_not(solidplot_def)] = zsmooth[np.bitwise_not(solidplot_def)]

                    im.set_array(z)
                    t.set_text(str(i))
                    plt.pause(self.pause)

                    for (field, ii, j) in zip(self.probe_fields, self.probe_ix, self.probe_iy):
                        self.probe_vals[field + str(ii) + '_' + str(j)].append(getattr(self.elas, field)[ii, j])

                    self.iplot.append(i)
        else:
            for i in range(0, self.nstep):
                self.elas.explicit_step()
        self.elas.get_results()

######################--------------------Game interface---------------################

# --- SHADERS  ---
VTX_SHADER = """
#version 330
in vec2 in_pos; 

// Textures RGBA from solver
uniform sampler2D u_tex_pos_vel;    
uniform sampler2D u_tex_stress_old; 
uniform sampler2D u_tex_solid; 
uniform sampler2D u_tex_flags;      // static level flags: r = level entry, g = level exit, b = exclusion zone

uniform vec2 u_disp_scale; 
uniform float u_max_stress;

uniform int u_mode;
uniform float u_amp;
uniform float point_size;

out float v_stress;
flat out float v_flag;              // 0 = normal cell, 1 = level entry, 2 = level exit
flat out float v_excl;              // 1 = the cell is in an exclusion zone

void main() {
    // Mapping [-1, 1] --> [0, 1] to read texture
    vec2 uv = vec2((in_pos.x + 1.0) * 0.5, (1.0 - in_pos.y) * 0.5);

    float is_solid = texture(u_tex_solid, uv).r;
    float is_solid_not_uimp = texture(u_tex_solid, uv).g; 

    vec3 flags = texture(u_tex_flags, uv).rgb;
    v_flag = (flags.g > 0.5) ? 2.0 : ((flags.r > 0.5) ? 1.0 : 0.0);
    v_excl = (flags.b > 0.5) ? 1.0 : 0.0;

    if (is_solid < 0.5) {
        // empty points are projected outside of screen
        gl_Position = vec4(-2.0, -2.0, -2.0, 1.0);
        return;
    }

    vec4 pv = texture(u_tex_pos_vel, uv);
    vec4 stress = texture(u_tex_stress_old, uv);

    float solver_ux = pv.r; 
    float solver_uy = pv.g; 

    // fixed solid is red, the color of the rest depends on upper edge shear stress (normalized)
    if (is_solid > 0.5 && is_solid_not_uimp < 0.5) {
        v_stress = 1.0; 
    } else {
        vec4 stress = texture(u_tex_stress_old, uv);
        v_stress = stress.g / u_max_stress;
    }

    vec2 final_pos = in_pos;
    if (u_mode == 1) {
        vec2 disp = vec2(solver_uy * u_disp_scale.x, -solver_ux * u_disp_scale.y);
        final_pos += disp * u_amp; 
    }

    gl_Position = vec4(final_pos, 0.0, 1.0);
    gl_PointSize = point_size; 
}
"""

FRAG_SHADER = """
#version 330
in float v_stress;
flat in float v_flag;
flat in float v_excl;
out vec4 f_color;

const float EXCLUSION_DARKEN = 0.8;   // color factor of the solid cells inside an exclusion zone (1 = no change)

void main() {
    if (v_flag > 1.5) {
        f_color = vec4(0.6, 0.0, 0.8, 1.0);   // level exit : violet
    } else if (v_flag > 0.5) {
        f_color = vec4(0.0, 0.6, 0.0, 1.0);   // level entry : dark green
    } else {
        // Clamping to avoid weird colors for high stress values
        float s = clamp(v_stress, -1.0, 1.0);
        f_color = vec4(s, 0.5 * (1.0 - s), 1.0 - s, 1.0);
    }
    // Solid cells of the exclusion zones (where the character cannot walk) are darker
    f_color.rgb *= mix(1.0, EXCLUSION_DARKEN, v_excl);
}
"""

# --- Background image shaders: full-screen quad, no vertex buffer needed ---
BG_VTX_SHADER = """
#version 330
out vec2 v_uv;

void main() {
    // Triangle strip of 4 vertices generated from gl_VertexID: (0,0) (1,0) (0,1) (1,1)
    vec2 p = vec2(float(gl_VertexID & 1), float((gl_VertexID >> 1) & 1));
    v_uv = p;
    gl_Position = vec4(p * 2.0 - 1.0, 0.0, 1.0);
}
"""

BG_FRAG_SHADER = """
#version 330
uniform sampler2D u_tex_bg;
in vec2 v_uv;
out vec4 f_color;

void main() {
    f_color = vec4(texture(u_tex_bg, v_uv).rgb, 1.0);
}
"""


# --- Character shaders: one textured quad, anchored (bottom center) on a cell of the simulation grid ---
# In simulation mode the quad follows the displacement of the cell, read from the simulation texture.
CHAR_VTX_SHADER = """
#version 330
uniform sampler2D u_tex_pos_vel;
uniform vec2 u_cell_pos;     // NDC position of the cell in the undeformed frame
uniform vec2 u_cell_uv;      // texture coordinates of the cell (same mapping as VTX_SHADER)
uniform vec2 u_disp_scale;
uniform vec2 u_size;         // sprite width and height, in NDC units
uniform int u_mode;
uniform float u_amp;
out vec2 v_uv;

void main() {
    // Triangle strip of 4 vertices generated from gl_VertexID: (0,0) (1,0) (0,1) (1,1)
    vec2 c = vec2(float(gl_VertexID & 1), float((gl_VertexID >> 1) & 1));

    vec2 pos = u_cell_pos;
    if (u_mode == 1) {
        vec4 pv = texture(u_tex_pos_vel, u_cell_uv);
        pos += vec2(pv.g * u_disp_scale.x, -pv.r * u_disp_scale.y) * u_amp;  // same as VTX_SHADER
    }
    gl_Position = vec4(pos + vec2((c.x - 0.5) * u_size.x, c.y * u_size.y), 0.0, 1.0);
    v_uv = c;
}
"""

CHAR_FRAG_SHADER = """
#version 330
uniform sampler2D u_tex_char;
in vec2 v_uv;
out vec4 f_color;

void main() {
    f_color = texture(u_tex_char, v_uv);
}
"""


def make_default_character_surface():
    """Simple sprite used when no character image is given (or when it cannot be loaded)."""
    surf = pygame.Surface((24, 40), pygame.SRCALPHA)
    outline, body, skin = (20, 20, 20), (255, 160, 0), (255, 220, 170)
    pygame.draw.circle(surf, outline, (12, 8), 8)
    pygame.draw.circle(surf, skin, (12, 8), 6)
    pygame.draw.rect(surf, outline, (6, 15, 12, 14), border_radius=3)
    pygame.draw.rect(surf, body, (8, 17, 8, 10), border_radius=2)
    pygame.draw.rect(surf, outline, (7, 29, 4, 10))
    pygame.draw.rect(surf, outline, (13, 29, 4, 10))
    return surf


class SimulationApp:
    """
    TODO now need to add cursor size button, param menu.
    This class is the actual game interface
    solver = instance of the core/ElasticProblem class
    ctx = modernGL context (which would have been created for the creation of "solver")
    Lots of kwargs
    """
    def __init__(self, solver, ctx, **kwargs):
        self.solver = solver
        self.ctx = ctx
        self.H, self.W = solver.solid.shape #Simulation size

        self.screen_size = kwargs.get('screen_size', (800, 800)) #screen size
        self.button_size = 40 #for bottom toolbar buttons
        self.toolbar_height = self.button_size + 20

        # --- Score bar (toolbar, bottom right): number of free solid pixels (solid_not_uimp) ---
        # Markers: "0" = value when the level was loaded, "Par" = reference value, "PB" = personal best
        self.par = kwargs.get('par', None)
        self.personal_best = kwargs.get('personal_best', None)
        self.gold = kwargs.get('gold', None)

        self.n_free_initial = int(np.count_nonzero(solver.solid_not_uimp))
        self.n_free = self.n_free_initial  # current count, refreshed by update_free_count()
        # Value at the right end of the bar (optional bar_max, otherwise self.par)
        self.bar_max = kwargs.get('bar_max', None) or self.par
        if self.bar_max <= 0:
            self.bar_max = 1.0
        self.bar_labels_below = True   # False : marker labels above the bar
        self.bar_right_margin = 40     # px between the bar and the right edge of the window
        self.count_every = 5           # in simulation mode, read the count from the GPU every N frames
        self._count_tick = 0

        # --- End of level: a panel is shown when the character reaches a level exit cell ---
        self.level_file = kwargs.get('level_file', None)  # yaml file of the level, updated on a new personal best
        self.level_completed = False
        self.completion = None   # filled when the level is completed: score, previous personal best, new_pb
        self.score_frozen = False   # True after 'Keep playing': the game goes on but the score no longer changes
        self.snapshot = None   # state saved when the simulation is started, see save_snapshot()
        # Lost bricks: initial bricks or at least partially damaged bricks that disappeared (destroyed or erased).
        # They keep counting as used material, lost_brick_points each (1 = as if they were still there).
        self.lost_count = 0
        self.lost_brick_points = 1

        self.nbstep = kwargs.get('nbstep', 10) #number of simulation steps for each game frame
        self.f_attract_const = kwargs.get('f_attract_const', 1e-2) # magnitude of the attraction force when clicking during simulation
        self.fx_grav = kwargs.get('fx_grav', 0.0) # volumic force in the x direction
        self.fy_grav = kwargs.get('fy_grav', 0.0) # volumic force in the y direction
        self.tau_damage = kwargs.get('tau_damage', 1.0) #characteristic time for damage build up
        self.tau_damage_filter = kwargs.get('tau_damage_filter', 1.0) #characteristic time of low pass filter for damage
        self.damage_stress = kwargs.get('damage_stress', 1.0) #stress threshold value for damage
        self.damage_stress_max = kwargs.get('damage_stress_max', 2 * self.damage_stress) #stress max max value before damage=1
        if self.damage_stress_max <= self.damage_stress:
            self.damage_stress_max = 2 * self.damage_stress

        self.max_stress_plot = kwargs.get('max_stress_plot', 1.0) # stress normalization factor
        self.f_transient_mag = kwargs.get('f_transient_mag', 0.0) #transient force amplitude, temporary
        if kwargs.get('f_transient_freq', 1.0) > 0.0:
            self.f_transient_omega = 2*np.pi * kwargs.get('f_transient_freq', 1.0) #transient force pulsation, temporary
        self.t = 0.0

        self.level_entry = kwargs.get('level_entry', self.solver.solid)
        if not np.any(self.level_entry):
            self.level_entry = self.solver.solid
        self.level_exit = kwargs.get('level_exit', np.zeros_like(self.solver.solid))


        #Defining constants and grid for openGL display
        self.point_size = self.screen_size[0] / self.W + 0.5

        self.ctx.enable(moderngl.PROGRAM_POINT_SIZE)
        self.prog = self.ctx.program(vertex_shader=VTX_SHADER, fragment_shader=FRAG_SHADER)

        #Static grid
        x = np.linspace(-1, 1, self.W)
        y = np.linspace(1, -1, self.H)
        gx, gy = np.meshgrid(x, y)
        self.pos_init = np.stack([gx, gy], axis=-1).astype('f4')

        self.vbo_pos = self.ctx.buffer(self.pos_init.tobytes())
        self.vao = self.ctx.vertex_array(self.prog, [(self.vbo_pos, '2f', 'in_pos')])

        # Level entry / exit / exclusion cells: static flags read by the point shader to color them
        # (dark green / violet / darker color).
        # The masks given by the level are used as they are: self.level_entry may have been replaced by the
        # solid cells above (when the level has no entry), which must not be displayed as an entry.
        def as_level_mask(mask):
            mask = np.asarray(mask, dtype=bool)
            return mask if mask.shape == self.solver.solid.shape else np.zeros(self.solver.solid.shape, dtype=bool)

        entry_mask = as_level_mask(kwargs.get('level_entry', None))
        exit_mask = as_level_mask(kwargs.get('level_exit', None))
        self.exit_cells = exit_mask   # cells where the character completes the level
        # Exclusion zones of the level image (transparent zones): the character cannot enter them
        self.exclusion_cells = as_level_mask(kwargs.get('exclusion_mask', None))
        data_flags = (np.stack([entry_mask, exit_mask, self.exclusion_cells], axis=-1) * 255).astype('u1')
        self.tex_flags = self.ctx.texture(self.solver.solid.shape[::-1], 3, data=data_flags.tobytes(), dtype='f1')
        self.tex_flags.filter = (moderngl.NEAREST, moderngl.NEAREST)

        # Optional background image, displayed behind the simulation.
        # If no path is given (or loading fails), the plain clear color is kept.
        self.tex_bg = None
        bg_path = kwargs.get('background_image', None)
        if bg_path:
            try:
                surf_bg = pygame.image.load(str(bg_path))
                # flipped=True : OpenGL texture origin is the bottom-left corner
                data_bg = pygame.image.tostring(surf_bg, "RGB", True)
                self.tex_bg = self.ctx.texture(surf_bg.get_size(), 3, data_bg)
                self.tex_bg.repeat_x = False
                self.tex_bg.repeat_y = False
                self.tex_bg.build_mipmaps()
                self.tex_bg.filter = (moderngl.LINEAR_MIPMAP_LINEAR, moderngl.LINEAR)
                self.prog_bg = self.ctx.program(vertex_shader=BG_VTX_SHADER, fragment_shader=BG_FRAG_SHADER)
                self.prog_bg['u_tex_bg'].value = 3  # texture unit 3 (0 to 2 are used by the simulation)
                self.vao_bg = self.ctx.vertex_array(self.prog_bg, [])
            except Exception as e:
                print(f"Background image could not be loaded, using plain background. ({e})")
                self.tex_bg = None

        # --- Character: single sprite (no animation), moved with the arrow keys on solid cells only ---
        # Its position (char_i, char_j) is a cell (row, column) of the undeformed grid. In simulation mode
        # it is drawn at the displaced position of that cell.
        self.char_height = kwargs.get('character_height', None) or 6.0  # sprite height, in simulation cells
        self.char_move_period = 1   # frames between two moves while an arrow key stays pressed
        self.character_weight = kwargs.get('character_weight', 0.0) or 0.0  # force on the cell under the character
        self.char_cooldown = 0
        self.char_start = self.find_character_start()
        self.char_i, self.char_j = self.char_start if self.char_start is not None else (None, None)

        surf_char = None
        char_path = kwargs.get('character_image', None)
        if char_path:
            try:
                surf_char = pygame.image.load(get_resource_path(join('sample','data', char_path)))
            except Exception as e:
                print(f"Character image could not be loaded, using the default sprite. ({e})")
        if surf_char is None:
            surf_char = make_default_character_surface()
        # flipped=True : OpenGL texture origin is the bottom-left corner
        data_char = pygame.image.tostring(surf_char, "RGBA", True)
        self.tex_char = self.ctx.texture(surf_char.get_size(), 4, data_char)
        self.tex_char.repeat_x = False
        self.tex_char.repeat_y = False
        self.tex_char.build_mipmaps()
        self.tex_char.filter = (moderngl.LINEAR_MIPMAP_LINEAR, moderngl.LINEAR)
        self.prog_char = self.ctx.program(vertex_shader=CHAR_VTX_SHADER, fragment_shader=CHAR_FRAG_SHADER)
        self.prog_char['u_tex_pos_vel'].value = 0   # same texture unit as the simulation points
        self.prog_char['u_tex_char'].value = 4      # texture unit 4 (0 to 2 simulation, 3 background)
        self.vao_char = self.ctx.vertex_array(self.prog_char, [])
        # Sprite size in NDC units of the simulation viewport (screen width x height above the toolbar)
        sim_h_px = self.screen_size[1] - self.toolbar_height
        sprite_h_px = self.char_height * sim_h_px / self.H
        sprite_w_px = sprite_h_px * surf_char.get_width() / surf_char.get_height()
        self.char_size_ndc = (sprite_w_px / (self.screen_size[0] / 2.0), sprite_h_px / (sim_h_px / 2.0))

        # Pre computing displacement scale
        self.scale_x = 2.0 / (self.W * self.solver.lm)
        self.scale_y = 2.0 / (self.H * self.solver.lm)

        self.running = True
        # Worlds: has_next_level tells if the world has a level after this one; exit_action is read by the caller
        # when run() returns: 'next' = the player asked for the next level, None = quit.
        self.has_next_level = bool(kwargs.get('has_next_level', False))
        self.exit_action = None
        self.gx_old = 1.0
        self.gy_old = 1.0

        # ==========================================
        # ---   Custom mouse cursor initializations ---
        # ==========================================
        self.cursor_state = None
        self.cursor_size_min = 2
        self.cursor_size_max = 6
        self.cursor_size = self.cursor_size_min
        self.cursor_size_state = False

        # SYstem cursor
        self.cursor_ui = pygame.cursors.Cursor(pygame.SYSTEM_CURSOR_ARROW)

        # Draw cursor ( rectangle )
        cell_width_px = self.screen_size[0] / self.W
        cell_height_px = (self.screen_size[1] - self.toolbar_height) / self.H

        def draw_square_cursor(size):
            cw = max(2, int(size * cell_width_px))
            ch = max(2, int(size * cell_height_px))

            # Creation of transparent surface
            surf_draw = pygame.Surface((cw, ch), pygame.SRCALPHA)

            # Drawing dashed line
            dash = 3
            colors = [(255, 255, 255), (0, 0, 0)]
            for i, x in enumerate(range(0, cw, dash)):
                color = colors[i % 2]
                x_end = min(x + dash - 1, cw - 1)
                pygame.draw.line(surf_draw, color, (x, 0), (x_end, 0))
                pygame.draw.line(surf_draw, color, (x, ch - 1), (x_end, ch - 1))
            for i, y in enumerate(range(0, ch, dash)):
                color = colors[i % 2]
                y_end = min(y + dash - 1, ch - 1)
                pygame.draw.line(surf_draw, color, (0, y), (0, y_end))
                pygame.draw.line(surf_draw, color, (cw - 1, y), (cw - 1, y_end))

            # Click "Hotspot"
            # self.cursor_draw = pygame.cursors.Cursor((cw // 2, ch // 2), surf_draw) # hotspot in square center
            return pygame.cursors.Cursor((int(cell_width_px) // 2, int(cell_height_px) // 2), surf_draw) # hotspot in center of upper left simu pixel

        self.cursor_min = draw_square_cursor(self.cursor_size_min)
        self.cursor_max = draw_square_cursor(self.cursor_size_max)

        # Simulation cursor (PNG or crosshair)
        try:
            surf_simu = pygame.image.load(get_resource_path(join('sample', 'data', 'cursor_simu.png'))).convert_alpha()
            # re Dimension
            surf_simu = pygame.transform.smoothscale(surf_simu, (24, 24))

            # Hotspot at image center
            self.cursor_simu = pygame.cursors.Cursor((surf_simu.get_width() // 2, surf_simu.get_height() // 2),
                                                     surf_simu)
        except Exception as e:
            print(f"Image cursor_simu.png not found, using crosshair. ({e})")
            self.cursor_simu = pygame.cursors.Cursor(pygame.SYSTEM_CURSOR_CROSSHAIR)


        # --- IMGUI Toolbox interface init ---
        self.mode_simu = False
        self.draw_fixed = False
        self.state_rubber = False
        self.state_gravity = True
        self.state_settings = False
        self.state_empty2 = False
        self.imgui_context = imgui.create_context()
        self.impl = PygameRenderer()

        def create_ui_texture_file(filename):
            image = pygame.image.load(filename).convert_alpha()
            image = pygame.transform.smoothscale(image, (self.button_size, self.button_size))
            img_data = pygame.image.tostring(image, "RGBA", False)

            return self.ctx.texture((self.button_size, self.button_size), 4, img_data)

        #INITIALIZE BUTTONS
        self.tex_btn_passive = {}
        self.tex_btn_active = {}
        # mode simu / state gravity / draw fixed/ rubber / state_setting
        #option for later : reset pos/velocity, save simulation, load simulation
        for button_id in ["mode_simu", "state_gravity", "draw", "draw_fixed", "state_rubber", "cursor_size_state", "reset", "state_setting", "restore", "next"]:
            self.tex_btn_passive[button_id] = create_ui_texture_file(get_resource_path(join('sample', 'data', button_id + '_passive.png')))
            self.tex_btn_active[button_id]  = create_ui_texture_file(get_resource_path(join('sample', 'data', button_id + '_active.png')))

        # Attractor init
        file_path = get_resource_path(join('sample','update_f_imp.glsl'))
        with open(file_path, 'r') as file:
            source_code_f_imp = file.read()
        data_att = np.stack([np.zeros(self.solver.solid.shape), np.zeros(self.solver.solid.shape),
                             np.zeros(self.solver.solid.shape),
                              np.zeros(self.solver.solid.shape)], axis=-1).astype('f4')
        self.tex_att = self.ctx.texture(self.solver.solid.shape[::-1], 4, data=data_att.tobytes(), dtype='f4')


        self.update_f_imp = self.ctx.compute_shader(source_code_f_imp)

        self.update_f_imp['u_mouse_active'].value = 0.0
        self.update_f_imp['u_mouse_col'].value = 0.0
        self.update_f_imp['u_mouse_row'].value = 0.0
        self.update_f_imp['u_f_attract'].value = 0.0
        self.update_f_imp['lm'].value = self.solver.lm
        self.update_f_imp['width'] = self.solver.solid.shape[1]
        self.update_f_imp['height'] = self.solver.solid.shape[0]
        self.update_f_imp['transient_force_active'].value = 1.0
        self.update_f_imp['f_transient_mag'].value = self.f_transient_mag
        self.update_f_imp['omega_t'].value = 0
        self.update_f_imp['character_weight'].value = self.character_weight
        self.update_f_imp['u_char_active'].value = 0
        self.update_f_imp['u_char_col'].value = 0
        self.update_f_imp['u_char_row'].value = 0

        self.tex_att.bind_to_image(6, read=True, write=True)

        #Gravity toggle init
        file_path = get_resource_path(join('sample','toggle_gravity.glsl'))
        with open(file_path, 'r') as file:
            source_code_grav = file.read()

        self.toggle_gravity = self.ctx.compute_shader(source_code_grav)
        self.toggle_gravity['fx'].value = self.fx_grav
        self.toggle_gravity['fy'].value = self.fy_grav
        self.toggle_gravity['width'].value = self.solver.solid.shape[1]
        self.toggle_gravity['height'].value = self.solver.solid.shape[0]
        self.toggle_gravity['activate'].value = self.state_gravity

        # Damage compute init
        file_path = get_resource_path(join('sample', 'update_damage.glsl'))
        with open(file_path, 'r') as file:
            source_code_damage = file.read()
        # Damage texture
        self.damage1 = np.zeros(self.solver.solid.shape)
        self.damage2 = np.zeros(self.solver.solid.shape)
        # Tiny damage given to every brick of the initial solid: a brick that disappears while it has some
        # damage counts in the score (see SimulationApp.lost_count), so no copy of the initial solid is needed.
        self.initial_damage = 1e-6
        self.damage2[self.solver.solid] = self.initial_damage   # initial solid: tiny damage from the start
        data_damage = np.stack([self.damage1, self.damage2], axis=-1).astype('f4')
        self.tex_damage = self.ctx.texture(self.solver.solid.shape[::-1], 2, data=data_damage.tobytes(), dtype='f4')

        self.update_damage_gpu = self.ctx.compute_shader(source_code_damage)

        self.update_damage_gpu['width'] = self.solver.solid.shape[1]
        self.update_damage_gpu['height'] = self.solver.solid.shape[0]
        self.update_damage_gpu['dt_by_tau_filter'] = (
                np.min([1.0,1/60 / self.tau_damage_filter])) # Assuming 60fps
        self.update_damage_gpu['damage_stress'] = self.damage_stress
        #damage max = 1/2 * (damage stress _max - damage_stress)**2
        self.update_damage_gpu['damage_max2'] = 1/2 * (self.damage_stress_max - self.damage_stress)**2

        self.update_damage_gpu['nu'] = self.solver.elas_lambda / 2 / (self.solver.elas_lambda + self.solver.elas_mu)


        self.tex_damage.bind_to_image(7, read=True, write=True)

        # Remove solid init
        file_path = get_resource_path(join('sample', 'remove_damaged.glsl'))
        with open(file_path, 'r') as file:
            source_code_remove = file.read()

        self.remove_damaged_gpu = self.ctx.compute_shader(source_code_remove)

        self.remove_damaged_gpu['width'] = self.solver.solid.shape[1]
        self.remove_damaged_gpu['height'] = self.solver.solid.shape[0]
        self.remove_damaged_gpu['scalex'] = 1 / self.solver.lm
        self.remove_damaged_gpu['scaley'] = 1 / self.solver.lm
        # Counter of the bricks removed on the GPU while damaged (storage buffer read by drain_lost_counter())
        self.buf_lost = self.ctx.buffer(np.zeros(1, dtype=np.uint32).tobytes())
        self.buf_lost.bind_to_storage_buffer(binding=8)

    def update_free_count(self, force=False):
        """Refresh self.n_free, the number of free (not fixed) solid pixels.
        Drawing mode: the solver arrays are up to date. Simulation mode: pixels are destroyed on the GPU,
        so the mask texture is read back (small texture, but only every few frames, or now if force=True).
        Once the score is frozen (end of level panel, 'Keep playing') the count no longer changes."""
        if self.score_frozen:
            return
        if not self.mode_simu:
            self.n_free = int(np.count_nonzero(self.solver.solid_not_uimp))
            self._count_tick = 0
            return
        if force or self._count_tick % self.count_every == 0:
            data = self.solver.tex_masks.read()
            masks = np.frombuffer(data, dtype=np.uint8).reshape(self.H, self.W, 2)
            self.n_free = int(np.count_nonzero(masks[:, :, 1]))
        self._count_tick += 1

    def draw_score_bar(self):
        """Draw the score bar on the right of the toolbar.
        Must be called between imgui.begin("Toolbar") and imgui.end()."""
        draw_list = imgui.get_window_draw_list()
        col = imgui.get_color_u32_rgba
        col_white = col(1.0, 1.0, 1.0, 1.0)
        col_black = col(0.0, 0.0, 0.0, 1.0)
        col_blue = col(0.1, 0.45, 1.0, 1.0)
        col_marker = col_white  # a black marker would be invisible on the black empty part of the bar

        top = self.screen_size[1] - self.toolbar_height
        bar_w = int(np.clip(0.32 * self.screen_size[0], 200, 480))
        bar_h = 22
        text_h = imgui.get_text_line_height()
        x1 = self.screen_size[0] - self.bar_right_margin
        x0 = x1 - bar_w
        if self.bar_labels_below:
            y0 = top + 8
            label_y = y0 + bar_h + 5
        else:
            label_y = top + 5
            y0 = label_y + text_h + 4
        y1 = y0 + bar_h

        # Bar: blue background, black filling, white outline
        draw_list.add_rect_filled(x0, y0, x1, y1, col_blue, bar_h / 2)
        frac = bar_fraction(self.used_material(), self.bar_max)
        if frac > 0:
            draw_list.add_rect_filled(x0 + 2, y0 + 2, x0 + 2 + (bar_w - 4) * frac, y1 - 2, col_black, (bar_h - 4) / 2)
        draw_list.add_rect(x0, y0, x1, y1, col_white, bar_h / 2, thickness=2.0)

        # Vertical markers with their label, for now keep only PB
        for value, label in ((self.personal_best, "PB"),(self.gold, "G")):
            if value is None:
                continue
            f = bar_fraction(self.bar_max - value, self.bar_max)
            if f is None or f == 0 or f == 1:
                continue
            mx = x0 + 2 + (bar_w - 4) * f
            draw_list.add_line(mx, y0 - 3, mx, y1 + 3, col_marker, 3.0)
            tw = imgui.calc_text_size(label)[0]
            tx = min(max(mx - tw / 2, x0), x1 - tw)
            draw_list.add_text(tx, label_y, col_white, label)

        # Exact count, on the left of the bar
        imgui.set_window_font_scale(2.0)
        txt = str(self.current_score())
        tw = imgui.calc_text_size(txt)[0]
        text_h = imgui.get_text_line_height()
        draw_list.add_text(x0 - 12 - tw, y0 + (bar_h - text_h) / 2, col_white, txt)
        imgui.set_window_font_scale(1.0)

    # ==========================================
    # ---   Character ---
    # ==========================================
    def find_character_start(self):
        """Starting cell: the leftmost cell of level_entry, the topmost one among those on that column.
        Without level_entry cells, the same rule is applied to the solid cells. None if there is no solid at all.
        Cells of the exclusion zones are avoided, unless there is no other choice."""
        for allow_excluded in (False, True):
            for mask in (self.level_entry, self.solver.solid):
                if not allow_excluded:
                    mask = mask & ~self.exclusion_cells
                # Transposed matrix: np.argwhere lists the cells column by column (leftmost first),
                # from top to bottom in each column, so the first one is the right one. Pairs are (column, row).
                cells = np.argwhere(mask.T)
                if len(cells) > 0:
                    return (int(cells[0][1]), int(cells[0][0]))  # (row, column)
        return None

    def respawn_character(self):
        self.char_i, self.char_j = self.char_start if self.char_start is not None else (None, None)
        self.char_cooldown = 0

    def current_solid_mask(self):
        """Boolean matrix of the solid cells. In simulation mode cells are destroyed on the GPU,
        so the mask texture is read back (small texture)."""
        if not self.mode_simu:
            return self.solver.solid
        data = self.solver.tex_masks.read()
        return np.frombuffer(data, dtype=np.uint8).reshape(self.H, self.W, 2)[:, :, 0] > 0

    def update_character(self):
        """Move the character with the arrow keys, one cell at a time, only onto solid cells."""
        if self.char_i is None:
            return
        # Current solid cells (in simulation mode: read back from the GPU, once per frame)
        solid = self.current_solid_mask()
        # The cell under the character was erased (drawing mode) or destroyed (simulation mode): respawn
        if not solid[self.char_i, self.char_j]:
            self.respawn_character()
            return
        if self.char_cooldown > 0:
            self.char_cooldown -= 1
            return
        keys = pygame.key.get_pressed()
        di = int(keys[pygame.K_DOWN]) - int(keys[pygame.K_UP])      # rows increase downwards on screen
        dj = int(keys[pygame.K_RIGHT]) - int(keys[pygame.K_LEFT])
        if di == 0 and dj == 0:
            return
        # Diagonal first when two arrows are pressed, then each direction alone (slide along walls)
        for ddi, ddj in ((di, dj), (di, 0), (0, dj)):
            if ddi == 0 and ddj == 0:
                continue
            ni, nj = self.char_i + ddi, self.char_j + ddj
            if (0 <= ni < self.H and 0 <= nj < self.W and solid[ni, nj] and self.mode_simu
                    and not self.exclusion_cells[ni, nj]):   # exclusion zones are forbidden to the character
                self.char_i, self.char_j = ni, nj
                self.char_cooldown = self.char_move_period
                if self.exit_cells[ni, nj]:
                    self.complete_level()
                break

    def draw_character(self):
        """Draw the character sprite. Must be called with the simulation viewport already set."""
        if self.char_i is None:
            return
        # Same mapping as the grid points: x from -1 to 1 along columns, y from 1 to -1 along rows
        x = -1.0 + 2.0 * self.char_j / max(self.W - 1, 1)
        y = 1.0 - 2.0 * self.char_i / max(self.H - 1, 1)
        self.solver.tex_pos_vel.use(location=0)
        self.tex_char.use(location=4)
        self.prog_char['u_cell_pos'].value = (x, y)
        self.prog_char['u_cell_uv'].value = ((x + 1.0) * 0.5, (1.0 - y) * 0.5)
        self.prog_char['u_disp_scale'].value = (self.scale_x, self.scale_y)
        self.prog_char['u_size'].value = self.char_size_ndc
        self.prog_char['u_mode'].value = 1 if self.mode_simu else 0
        self.prog_char['u_amp'].value = 1.0
        self.ctx.enable(moderngl.BLEND)
        self.vao_char.render(moderngl.TRIANGLE_STRIP, vertices=4)
        self.ctx.disable(moderngl.BLEND)

    # Boiler plate button drawing function for IMGUI
    # ==========================================
    # ---   End of level ---
    # ==========================================
    def current_score(self):
        """Score = what is left of the material budget (the number displayed next to the score bar)."""
        return int(round(self.bar_max - self.used_material()))

    def used_material(self):
        """Material counted against the budget: the free bricks added to the initial ones, plus the lost bricks
        (initial bricks, or at least partially damaged ones, that disappeared). Losing such a brick no longer
        gives points back: n_free goes down by one and lost_count goes up by one."""
        return (self.n_free - self.n_free_initial) + self.lost_brick_points * self.lost_count

    def drain_lost_counter(self):
        """Add to lost_count the bricks removed on the GPU (remove_damaged.glsl) since the last call."""
        self.ctx.memory_barrier()   # the shader writes the counter, the CPU reads it
        n = int(np.frombuffer(self.buf_lost.read(), dtype=np.uint32)[0])
        if n:
            self.lost_count += n
            self.buf_lost.write(np.zeros(1, dtype=np.uint32).tobytes())

    def reset_lost_count(self, value=0):
        """Set lost_count (0 for a new level) and clear the GPU counter."""
        self.lost_count = value
        self.buf_lost.write(np.zeros(1, dtype=np.uint32).tobytes())

    def complete_level(self):
        """The character reached a level exit: freeze the game, show the panel and keep the personal best."""
        if self.level_completed or self.score_frozen:   # already completed (and the player kept playing)
            return
        self.update_free_count(force=True)   # exact count right now, not the one of a few frames ago
        score = self.current_score()
        previous_pb = self.personal_best
        new_pb = score > 0 and (previous_pb is None or score > previous_pb)
        self.completion = {'score': score, 'pb': previous_pb, 'new_pb': new_pb, 'gold': self.gold}
        if new_pb:
            self.personal_best = score       # the PB marker of the score bar moves right away
            if self.level_file:
                try:
                    update_yaml_value(self.level_file, 'personal_best', score)
                except Exception as e:
                    print(f"Personal best could not be written in {self.level_file}. ({e})")
        self.level_completed = True

    def retry_level(self):
        """Retry button of the end of level panel: same as the reset button of the toolbar."""
        self.reset_level()   # also hides the panel
        if self.mode_simu:
            self.toggle_simu()

    def continue_playing(self):
        """'Keep playing' button of the end of level panel: the game goes on, the score stays as it is
        (count frozen, no new level completion, personal best not touched again) until the next reset."""
        self.score_frozen = True
        self.level_completed = False   # hides the panel, the simulation and the character run again

    def save_snapshot(self):
        """Copy of everything that defines the state when the simulation is started: displacements, speeds,
        stresses, solid, imposed displacements, forces (solver), damage, time, and the character position.
        The GPU textures are filled from these fields when the simulation starts, so nothing else is needed."""
        self.snapshot = {'solver': self.solver.get_state(),
                         'damage1': self.damage1.copy(), 'damage2': self.damage2.copy(),
                         't': self.t, 'character': (self.char_i, self.char_j), 'lost_count': self.lost_count}

    def restore_snapshot(self):
        """Back to the state saved by save_snapshot(), in drawing mode (press play to run it again)."""
        if self.snapshot is None:
            return
        snap = self.snapshot
        self.solver.ctx.finish()   # wait for the GPU before the buffers are rewritten
        self.mode_simu = False     # the simulation fields on the GPU are dropped, no need to read them back
        self.solver.set_state(snap['solver'])
        self.damage1 = snap['damage1'].copy()
        self.damage2 = snap['damage2'].copy()
        self.solver.mod_solid_buffer_update()   # displacements, speeds, stresses, forces, solid -> GPU
        self.clear_att_buffer()                 # no attractor / transient / character force remembered
        self.clean_damage_buffer()              # damage -> GPU
        self.reset_lost_count(snap['lost_count'])
        self.t = snap['t']
        self.char_i, self.char_j = snap['character']
        self.char_cooldown = 0
        self.level_completed = False            # hide the end of level panel, the score runs again
        self.completion = None
        self.score_frozen = False

    def next_level(self):
        """'Next' button of the panel and of the toolbar: stop this level, the caller builds the next one."""
        if not self.has_next_level:
            return
        self.exit_action = 'next'
        self.running = False

    def quit_game(self):
        self.running = False

    def draw_completion_panel(self):
        """End of level panel, centered above the toolbar. Must be called inside an imgui frame."""
        if not self.level_completed or self.completion is None:
            return
        panel_w, panel_h = 520, 330
        imgui.set_next_window_position(self.screen_size[0] / 2, (self.screen_size[1] - self.toolbar_height) / 2,
                                       pivot_x=0.5, pivot_y=0.5)
        imgui.set_next_window_size(panel_w, panel_h)
        imgui.begin("Level completed panel",
                    flags=imgui.WINDOW_NO_TITLE_BAR | imgui.WINDOW_NO_RESIZE | imgui.WINDOW_NO_MOVE |
                          imgui.WINDOW_NO_COLLAPSE | imgui.WINDOW_NO_SCROLLBAR | imgui.WINDOW_NO_SAVED_SETTINGS)
        style = {'title': (2.0, None), 'success': (1.6, (0.3, 1.0, 0.3, 1.0)),
                 'info': (1.3, None), 'record': (1.6, (1.0, 0.8, 0.1, 1.0))}
        for text, kind in completion_messages(self.completion):
            scale, color = style[kind]
            imgui.set_window_font_scale(scale)
            imgui.set_cursor_pos_x((panel_w - imgui.calc_text_size(text)[0]) / 2)   # centered
            if color is None:
                imgui.text(text)
            else:
                imgui.text_colored(text, *color)
            imgui.set_window_font_scale(1.0)
            imgui.spacing()
        # Buttons at the bottom of the panel
        buttons = (("Retry", self.retry_level, True),
                   ("Keep playing", self.continue_playing, True),
                   ("Next", self.next_level, self.has_next_level),   # greyed out on the last level of the world
                   ("Quit", self.quit_game, True))
        button_w, button_h, gap = 110, 44, 16
        imgui.set_cursor_pos_y(panel_h - button_h - 25)
        imgui.set_cursor_pos_x((panel_w - len(buttons) * button_w - (len(buttons) - 1) * gap) / 2)
        for i, (label, action, enabled) in enumerate(buttons):
            if i > 0:
                imgui.same_line(spacing=gap)
            if not enabled:
                imgui.push_style_var(imgui.STYLE_ALPHA, 0.4)
            clicked = imgui.button(label, button_w, button_h)
            if not enabled:
                imgui.pop_style_var()
            if clicked and enabled:
                action()
                break
        imgui.end()

    def draw_image_button(self, button_id, state):
        imgui.push_id(str(button_id)) # remove if different texture for each button

        tex_id = self.tex_btn_active[button_id].glo if state else self.tex_btn_passive[button_id].glo
        clicked = imgui.image_button(tex_id, self.button_size, self.button_size)
        imgui.same_line(spacing=15)

        imgui.pop_id()# remove if different texture for each button
        return clicked

    # Function to switch from simulation to drawing
    def toggle_simu(self):
        self.mode_simu = not self.mode_simu
        if self.mode_simu:
            self.save_snapshot()   # state of the drawing mode, before the simulation starts
            # Everything drawn so far (solid without any damage) gets the minimum damage: from now on,
            # losing one of these bricks counts in the score. Already damaged bricks keep their damage.
            self.damage2[self.solver.solid & (self.damage2 == 0)] = self.initial_damage
            self.solver.ctx.finish()
            self.solver.mod_solid_buffer_update()
            self.clear_att_buffer()  # the external forces buffer was rewritten: forget the previous forces
            self.clean_damage_buffer()
            # Reactivating gravity on the updated solid
            if self.state_gravity:  # removing gravity before solid update, reactivating it afterwards
                group_x = int(np.ceil(self.W / 16.0))
                group_y = int(np.ceil(self.H / 16.0))
                self.toggle_gravity.run(group_x, group_y)
            self.state_rubber = False
            self.draw_fixed = False
        else:
            self.update_f_imp['f_transient_mag'] = 0.0
            self.set_attractor_state(active=0.0)
            self.update_f_imp['f_transient_mag'] = self.f_transient_mag
            if not self.score_frozen:
                self.drain_lost_counter()
            self.solver.get_results()
            self.get_damage()

    def run(self):
        clock = pygame.time.Clock()

        while self.running:
            for event in pygame.event.get():
                # IMGui
                self.impl.process_event(event)

                if event.type == pygame.QUIT: self.running = False

                #Only keyboard shortcut : toggle simu ON/OFF
                # Maybe more shortcuts could be useful ?
                if event.type == pygame.KEYDOWN and event.key == pygame.K_SPACE:
                    self.toggle_simu()

            self.impl.process_inputs()
            io = imgui.get_io()
            io.display_size = self.screen_size # to avoid bug

            # ==========================================
            # --- Dynamic mouse cursor ---
            # ==========================================
            if io.want_capture_mouse:
                desired_cursor = "UI"
            elif self.mode_simu:
                desired_cursor = "SIMU"
            else:
                if self.cursor_size_state:
                    desired_cursor = "DRAW MAX"
                else:
                    desired_cursor = "DRAW MIN"
            # New cursor only if it has changed
            if self.cursor_state != desired_cursor:
                self.cursor_state = desired_cursor

                if desired_cursor == "UI":
                    pygame.mouse.set_cursor(self.cursor_ui)
                elif desired_cursor == "SIMU":
                    pygame.mouse.set_cursor(self.cursor_simu)
                elif desired_cursor == "DRAW MAX":
                    pygame.mouse.set_cursor(self.cursor_max)
                elif desired_cursor == "DRAW MIN":
                    pygame.mouse.set_cursor(self.cursor_min)
            # ========================================== ---
            # Mouse clicks (if not above toolbar)
            if not io.want_capture_mouse:
                m_left, _, m_right = pygame.mouse.get_pressed()
                mx, my = pygame.mouse.get_pos()
                gx = max(0, min(int((mx / self.screen_size[0]) * self.W), self.W - 1))
                gy = max(0, min(int((my / (self.screen_size[1] - self.toolbar_height)) * self.H), self.H - 1))

                if not self.mode_simu:
                    if m_left:
                        draw = 1
                    if m_right:
                        draw = 0
                    if self.state_rubber:
                        draw = 0

                    if m_left or m_right:
                        solid_before = self.solver.solid.copy()
                        dist = int(np.sqrt((gx - self.gx_old) ** 2 + (gy - self.gy_old) ** 2))
                        for i in range(1, dist + 2):
                            gxt = int(self.gx_old + (gx - self.gx_old) * i / (dist + 1))
                            gyt = int(self.gy_old + (gy - self.gy_old) * i / (dist + 1))
                            self.solver.mod_solid(gyt, gxt, draw,
                                                  self.draw_fixed, self.cursor_size)
                        self.solver.mod_solid_update_solid()
                        # Erased bricks that were initial or damaged count (damage2 > 0 for both)
                        erased = solid_before & np.bitwise_not(self.solver.solid)
                        self.lost_count += int(np.count_nonzero(erased & (self.damage2 > 0)))
                        self.damage1[np.bitwise_not(self.solver.solid)] = 0.0
                        self.damage2[np.bitwise_not(self.solver.solid)] = 0.0
                        self.clean_damage_buffer()

                    self.gx_old = gx
                    self.gy_old = gy
                else:
                    if m_left:
                        self.set_attractor_state(active=1.0, target_x=gx, target_y=gy, force=self.f_attract_const)
                    else:
                        self.set_attractor_state(active=0.0)
            else:
                # for safety
                if self.mode_simu:
                    self.set_attractor_state(active=0.0)

            # Explicit steps in simulation mode (frozen while the end of level panel is displayed)
            if self.mode_simu and not self.level_completed:
                self.t += 1 / 60
                for _ in range(self.nbstep):
                    self.solver.explicit_step()
                self.update_damage()
                self.ctx.memory_barrier(moderngl.SHADER_IMAGE_ACCESS_BARRIER_BIT)
                self.remove_damaged()
                self.ctx.memory_barrier(moderngl.SHADER_IMAGE_ACCESS_BARRIER_BIT)
                if not self.score_frozen:
                    self.drain_lost_counter()

            if not self.level_completed:
                self.update_character()
            self.update_free_count()

            # --- IMGUI toolbar drawing---
            imgui.new_frame()
            # Toolbar at screen bottom
            imgui.set_next_window_position(0, self.screen_size[1] - self.toolbar_height)
            imgui.set_next_window_size(self.screen_size[0], self.toolbar_height)

            imgui.begin("Toolbar", flags=imgui.WINDOW_NO_TITLE_BAR | imgui.WINDOW_NO_RESIZE | imgui.WINDOW_NO_MOVE)



            # Gravity button, toggle only if level already completed
            if self.mode_simu and self.score_frozen:
                if self.draw_image_button("state_gravity", self.state_gravity):
                    self.state_gravity = not self.state_gravity
                    self.toggle_gravity['activate'].value = self.state_gravity
                    group_x = int(np.ceil(self.W / 16.0))
                    group_y = int(np.ceil(self.H / 16.0))
                    self.toggle_gravity.run(group_x, group_y)
            else:
                self.draw_image_button("state_gravity", False)

            # Simulation/Draw button
            if self.draw_image_button("mode_simu", self.mode_simu):
                self.toggle_simu()
            # draw mode button
            state = not self.mode_simu and not self.draw_fixed and not self.state_rubber
            if self.draw_image_button("draw", state):
                self.draw_fixed = False
                if self.mode_simu:
                    self.toggle_simu()
                self.state_rubber = False

            # draw fixed mode button
            if self.score_frozen:
                if self.draw_image_button("draw_fixed", self.draw_fixed):
                    self.draw_fixed = not self.draw_fixed
                    if self.mode_simu:
                        self.toggle_simu()
                    self.state_rubber = False
            else:
                self.draw_image_button("draw_fixed", self.draw_fixed)

            #  Rubber button
            if self.draw_image_button("state_rubber", self.state_rubber):
                self.state_rubber = not self.state_rubber
                if self.mode_simu:
                    self.toggle_simu()
                self.draw_fixed = False

            #  Cursor size button
            if self.draw_image_button("cursor_size_state", self.cursor_size_state):
                self.cursor_size_state = not self.cursor_size_state
                if self.cursor_size_state:
                    self.cursor_size = self.cursor_size_max
                else:
                    self.cursor_size = self.cursor_size_min

            #  Reset button
            if self.draw_image_button("reset", False):
                self.reset_level()
                if self.mode_simu:
                    self.toggle_simu()

            #  Restore button : back to the state saved when the simulation was started (greyed out before the first run)
            can_restore = self.snapshot is not None
            restore_clicked = self.draw_image_button("restore", can_restore)
            if restore_clicked and can_restore:
                self.restore_snapshot()

            #  Next level button : available once the level is completed and the player chose 'Keep playing'
            can_next = self.has_next_level and self.score_frozen
            next_clicked = self.draw_image_button("next", can_next)
            if next_clicked and can_next:
                self.next_level()

            # #  Parameter button TODO
            # if self.draw_image_button("state_setting", self.state_settings):
            #     self.state_settings = not self.state_settings
            #     self.solver.reset()

            # Score bar (free solid count)
            self.draw_score_bar()

            imgui.end()

            self.draw_completion_panel()

            # --- Texture rendering ---
            self.ctx.clear(0.1, 0.1, 0.1)

            # Optional background image: drawn first, stretched over the area above the toolbar only
            # (same viewport as the simulation, so the toolbar keeps its plain background)
            if self.tex_bg is not None:
                self.ctx.viewport = (0, self.toolbar_height, self.screen_size[0], self.screen_size[1] - self.toolbar_height)
                self.tex_bg.use(location=3)
                self.vao_bg.render(moderngl.TRIANGLE_STRIP, vertices=4)


            self.solver.tex_pos_vel.use(location=0)
            self.prog['u_tex_pos_vel'].value = 0
            #
            # self.solver.tex_stress_old.use(location=1)
            self.tex_damage.use(location=1)
            self.prog['u_tex_stress_old'].value = 1

            self.solver.tex_masks.use(location=2)
            self.prog['u_tex_solid'].value = 2
            self.tex_flags.use(location=5)   # texture unit 5 (0 to 2 simulation, 3 background, 4 character)
            self.prog['u_tex_flags'].value = 5

            self.prog['u_mode'].value = 1 if self.mode_simu else 0
            self.prog['u_amp'].value = 1.0 # SHOULD BE =1 for destruction when out of screen
            self.prog['point_size'].value = self.point_size
            self.prog['u_disp_scale'].value = (self.scale_x, self.scale_y)
            self.prog['u_max_stress'].value = self.max_stress_plot

            #viewport modifications to plot simulation above the toolbar only
            self.ctx.viewport = (0, self.toolbar_height, self.screen_size[0], self.screen_size[1] - self.toolbar_height)
            self.vao.render(moderngl.POINTS, vertices=self.W * self.H)
            self.draw_character()

            self.ctx.viewport = (0, 0, self.screen_size[0], self.screen_size[1])

                # --- Interface rendering ---
            glBindVertexArray(0)
            glUseProgram(0)  # Deactivate physics shader
            glBindBuffer(GL_ARRAY_BUFFER, 0)  #
            glActiveTexture(GL_TEXTURE0)
            glBindSampler(0, 0)

            imgui.render()
            self.impl.render(imgui.get_draw_data())

            pygame.display.flip()
            clock.tick(60)
            pygame.display.set_caption(f"Mode: {'SIMULATION' if self.mode_simu else 'DRAW'} - FPS: {clock.get_fps():.0f}")

        self.close()

    def close(self):
        """Release the interface when the level stops, so that another level can be built afterwards."""
        try:
            self.impl.shutdown()
            imgui.destroy_context(self.imgui_context)
        except Exception as e:
            print(f"The interface could not be released cleanly. ({e})")

    def set_attractor_state(self, active=False, target_x=0, target_y=0, force=0.0):
        """
        Send mouse coordinates to  Compute Shader.
        """
        self.update_f_imp['u_mouse_active'].value = active
        self.update_f_imp['u_mouse_col'].value = target_x
        self.update_f_imp['u_mouse_row'].value = target_y
        self.update_f_imp['u_f_attract'].value = force
        self.update_f_imp['omega_t'] = self.f_transient_omega * self.t #transient force amplitude, temporary

        # Character weight: only while the simulation runs, with gravity on and the character on a cell.
        # When it is not applied the shader removes it (this is also how it is cancelled when leaving the simulation).
        weight_on = self.mode_simu and self.state_gravity and self.char_i is not None
        self.update_f_imp['u_char_active'].value = 1 if weight_on else 0
        if weight_on:
            self.update_f_imp['u_char_col'].value = int(self.char_j)
            self.update_f_imp['u_char_row'].value = int(self.char_i)

        group_x = int(np.ceil(self.W / 16.0))
        group_y = int(np.ceil(self.H / 16.0))

        self.update_f_imp.run(group_x, group_y)

    def update_damage(self):

        group_x = int(np.ceil(self.W / 16.0))
        group_y = int(np.ceil(self.H / 16.0))

        self.update_damage_gpu.run(group_x, group_y)

    def remove_damaged(self):

        group_x = int(np.ceil(self.W / 16.0))
        group_y = int(np.ceil(self.H / 16.0))

        self.remove_damaged_gpu.run(group_x, group_y)

    def reset_level(self):
        """Reload the level as it was loaded from the level file:
        solid, fixed points, displacements, speeds, stresses and damage are all restored."""
        self.level_completed = False   # hide the end of level panel
        self.completion = None
        self.score_frozen = False
        self.t = 0.0
        # Cancel the attractor/transient forces (and clear its buffer) before the buffers are rewritten
        self.update_f_imp['f_transient_mag'] = 0.0
        self.set_attractor_state(active=0.0)
        self.update_f_imp['f_transient_mag'] = self.f_transient_mag

        self.solver.ctx.finish()
        self.solver.reset(to_initial=True)
        self.clear_att_buffer()  # the external forces buffer was rewritten: forget the previous forces
        self.reset_damage()
        self.reset_lost_count()
        self.respawn_character()
        if self.mode_simu and self.state_gravity:
            # reset() rewrote the external forces without gravity: apply it again
            group_x = int(np.ceil(self.W / 16.0))
            group_y = int(np.ceil(self.H / 16.0))
            self.toggle_gravity.run(group_x, group_y)

    def clear_att_buffer(self):
        """Zero the buffer of the previous attractor / transient / character forces.
        Needed each time the external forces buffer is rewritten from the solver:
        the forces remembered in this buffer are then no longer in f_ext."""
        data = np.zeros((self.H, self.W, 4), dtype='f4')
        self.tex_att.write(data.tobytes())

    def reset_damage(self):
        # Also clear the CPU copies, otherwise toggle_simu() -> clean_damage_buffer() would write the old damage back
        self.damage1[:] = 0.0
        self.damage2[:] = 0.0
        self.damage2[self.solver.solid] = self.initial_damage   # the initial solid (restored by the reset) is slightly damaged
        self.clean_damage_buffer()

    def clean_damage_buffer(self):
        data_damage = np.stack([self.damage1, self.damage2], axis=-1).astype('f4')
        self.tex_damage.write(np.ascontiguousarray(data_damage).tobytes())

    def get_damage(self):
        data = self.tex_damage.read()
        res = np.frombuffer(data, dtype='f4').reshape(self.solver.solid.shape[0], self.solver.solid.shape[1], 2)
        self.damage1 = res[:, :, 0].copy()
        self.damage2 = res[:, :, 1].copy()

def completion_messages(completion):
    """Lines of the end of level panel, as (text, style) pairs.
    completion = {'score': int, 'pb': previous personal best or None, 'new_pb': bool}."""
    lines = [("Level completed", 'title')]
    if completion['score'] > 0:
        if completion['gold'] is None:
            lines.append(("Success !", 'success'))
        elif completion['score'] > completion['gold']:
            lines.append(("Gold !!", 'record'))
        else:
            lines.append(("Success !", 'success'))
    else:
        lines.append(("-", 'success'))
    lines.append(("Score : {}".format(completion['score']), 'info'))
    pb = completion['pb']
    lines.append(("Personal Best : {}".format(pb if pb is not None else "-"), 'info'))
    if completion['new_pb']:
        lines.append(("New personal best !", 'record'))
    return lines


def update_yaml_value(path, key, value):
    """Set a top-level `key: value` line of a yaml file without touching anything else.
    (yaml.dump would lose the comments and the layout of the file.)
    An existing `key:` line gets the new value and keeps its trailing comment; otherwise the line is added at the end."""
    with open(path, 'r', encoding='utf-8', newline='') as f:   # newline='' : keep the line endings of the file
        text = f.read()
    pattern = re.compile(r'^(' + re.escape(key) + r':[ \t]*)([^\s#][^#\r\n]*?)?([ \t]*(?:#[^\r\n]*)?)(?=\r?$)', re.M)

    def replace(match):
        head, tail = match.group(1), match.group(3)
        if not head.endswith((' ', '\t')):   # "key:" alone on its line
            head += ' '
        if tail.startswith('#'):
            tail = '  ' + tail
        return head + str(value) + tail

    text, n = pattern.subn(replace, text, count=1)
    if n == 0:
        eol = '\r\n' if '\r\n' in text else '\n'
        if text and not text.endswith('\n'):
            text += eol
        text += '{}: {}{}'.format(key, value, eol)
    tmp_path = str(path) + '.tmp'
    with open(tmp_path, 'w', encoding='utf-8', newline='') as f:
        f.write(text)
    os.replace(tmp_path, path)   # the level file is never left half written


def check_numbers(node, path=""):
    """check no numerical parameter was read as text.
    """
    if isinstance(node, dict):
        for key, value in node.items():
            if key not in ("image", "background", "character_image"):  # these are file paths
                check_numbers(value, path + "/" + str(key))
    elif isinstance(node, list):
        for i, value in enumerate(node):
            check_numbers(value, "{}[{}]".format(path, i))
    elif isinstance(node, str):
        raise ValueError("Parameter '{}' was read as text {!r} instead of number ".format(path, node))


def _resample_counts(mask, new_shape):
    """For a boolean matrix and a new shape, number of True source cells under each new cell.
    Upscaling: each new cell looks at the source cell under its center (nearest), so counts are 0 or 1.
    Downscaling: each new cell covers all the source cells it overlaps."""
    nx, ny = mask.shape
    new_nx, new_ny = new_shape

    def ranges(n_old, n_new):
        i = np.arange(n_new)
        if n_new >= n_old:  # upscaling : nearest source cell
            start = np.minimum(((i + 0.5) * n_old / n_new).astype(int), n_old - 1)
            end = start + 1
        else:  # downscaling : all the source cells covered by the new cell
            start = (i * n_old) // n_new
            end = -((-(i + 1) * n_old) // n_new)  # ceil
            end = np.minimum(np.maximum(end, start + 1), n_old)
        return start, end

    x0, x1 = ranges(nx, new_nx)
    y0, y1 = ranges(ny, new_ny)
    # 2D prefix sum : number of True cells in every rectangle, computed in one go
    S = np.zeros((nx + 1, ny + 1), dtype=np.int64)
    S[1:, 1:] = mask.astype(np.int64).cumsum(axis=0).cumsum(axis=1)
    return S[np.ix_(x1, y1)] - S[np.ix_(x0, y1)] - S[np.ix_(x1, y0)] + S[np.ix_(x0, y0)]


# ---------------------------------------------------------------------------
# Level image : every pixel belongs to exactly ONE class, found from its color.
# Colors are matched to the closest color of the palette, so anti-aliased edges
# (Gimp brushes, image scaling) do not create fake classes (no more "red + green = exit" mix).
# ---------------------------------------------------------------------------
LEVEL_EMPTY, LEVEL_EXIT, LEVEL_ENTRY, LEVEL_FIXED, LEVEL_FREE = 0, 1, 2, 3, 4
LEVEL_PALETTE = (                     # (class, RGB color)
    (LEVEL_EXIT,  (255, 0, 255)),     # violet : level exit (fixed solid)
    (LEVEL_ENTRY, (0, 255, 0)),       # green  : level entry (fixed solid)
    (LEVEL_FIXED, (255, 0, 0)),       # red    : fixed solid
    (LEVEL_FREE,  (0, 0, 255)),       # blue   : free solid
)                                     # black (anything else) : empty
# Exclusion zones: the character cannot walk there. They are painted in the level image (any color) with a
# transparency higher than this value, transparency being 255 - alpha (0 = opaque, 255 = fully transparent).
EXCLUSION_MIN_TRANSPARENCY = 10
EXCLUSION_MAX_TRANSPARENCY = 250
LEVEL_COLOR_TOLERANCE = 127           # max RGB distance to a palette color (0 to 441), farther pixels are empty


def classify_level_image(rgb):
    """rgb : uint8 array [x, y, 3]. Returns a matrix [x, y] of LEVEL_* classes."""
    rgb = rgb[:, :, :3].astype(np.int32)
    labels = np.full(rgb.shape[:2], LEVEL_EMPTY, dtype=np.int8)
    best = np.full(rgb.shape[:2], LEVEL_COLOR_TOLERANCE ** 2 + 1, dtype=np.int32)  # squared distances
    for level_class, color in LEVEL_PALETTE:
        dist = ((rgb - np.array(color, dtype=np.int32)) ** 2).sum(axis=2)
        closer = dist < best
        labels[closer] = level_class
        best[closer] = dist[closer]
    return labels


def resample_level_labels(labels, new_shape):
    """Resample a matrix of LEVEL_* classes to new_shape, without interpolation.
    Upscaling: nearest. Downscaling: a new cell is empty only if every source cell it covers is empty
    (thin features are kept), and otherwise:
      - level entry / exit if that class is strictly the most frequent one in the cell,
      - else fixed if the cell contains any RED (fixed) source cell (fixed supports stay anchored),
      - else free.
    Entry / exit pixels never make a cell red: no red ring appears around them where they touch blue.
    Each new cell gets exactly one class, so entry and exit cells never appear around each other."""
    if labels.shape == tuple(new_shape):
        return labels.copy()
    count = {k: _resample_counts(labels == k, new_shape)
             for k in (LEVEL_EXIT, LEVEL_ENTRY, LEVEL_FIXED, LEVEL_FREE)}
    total = sum(count.values())
    out = np.full(new_shape, LEVEL_EMPTY, dtype=np.int8)
    out[total > 0] = LEVEL_FREE
    out[count[LEVEL_FIXED] > 0] = LEVEL_FIXED
    for special in (LEVEL_ENTRY, LEVEL_EXIT):
        others = np.maximum.reduce([count[k] for k in count if k != special])
        out[count[special] > others] = special
    return out


def bar_fraction(value, bar_max):
    """Position of value on the score bar, between 0 and 1 (None if value is missing)."""
    if value is None or bar_max <= 0:
        return None
    return min(max(value / bar_max, 0.0), 1.0)

def load_world(world_name):
    """Read a world file (worlds/ folder): the default parameter file of the world (the values used when a level
    does not give them) and the list of its levels, played in this order. File names of the levels are
    relative to the levels/ folder."""
    path = get_resource_path(join('levels', world_name))
    with open(path, "r", encoding="utf-8") as f:
        world = yaml.safe_load(f) or {}
    levels = world.get('levels') or []
    if not levels:
        raise ValueError("World '{}' has no level: add a 'levels:' list".format(world_name))
    if not world.get('default_param_file'):
        raise ValueError("World '{}' has no 'default_param_file'".format(world_name))
    return {'name': world_name, 'default_param_file': str(world['default_param_file']),
            'levels': [str(level) for level in levels]}

def load_level(level_name):
    """Read the yaml level file and the associated images
    """

    level_path = get_resource_path(join('levels', level_name))
    with open(level_path, "r", encoding="utf-8") as f:
        params = yaml.safe_load(f)
    check_numbers(params)
    params['level_path'] = level_path   # used to save a new personal best


    # Level image: path relative to the levels/ folder
    image_path = get_resource_path(join('levels', params['image']))
    surf = pygame.image.load(str(image_path))
    surf = pygame.transform.flip(surf, True, False)
    surf = pygame.transform.rotate(surf, 90)

    rgb = pygame.surfarray.array3d(surf)
    labels = classify_level_image(rgb)

    # Transparency of the image (255 everywhere if there is no alpha channel). Same orientation as rgb.
    alpha = pygame.surfarray.array_alpha(surf)
    excluded = (((255 - alpha.astype(np.int16)) > EXCLUSION_MIN_TRANSPARENCY) &
                ((255 - alpha.astype(np.int16)) < EXCLUSION_MAX_TRANSPARENCY))   # zones forbidden to the character
    labels[alpha == 0] = LEVEL_EMPTY   # fully transparent pixels carry no level data, whatever their color

    # Optional uniform rescaling: the largest dimension of the grid becomes params["sim_size"]
    sim_size = params.get('sim_size')
    if sim_size is not None:
        sim_size = int(sim_size)
        if sim_size < 1:
            raise ValueError("sim_size must be a positive integer, got {}".format(sim_size))
        scale = sim_size / max(labels.shape)
        new_shape = tuple(max(1, int(round(n * scale))) for n in labels.shape)
        labels = resample_level_labels(labels, new_shape)
        excluded = _resample_counts(excluded, new_shape) > 0   # "any" rule: a thin exclusion line is kept

    level_entry = labels == LEVEL_ENTRY
    level_exit = labels == LEVEL_EXIT
    fixed = (labels == LEVEL_FIXED) | level_entry | level_exit   # entry and exit cells are fixed solid too

    solid = labels != LEVEL_EMPTY
    ux_imp = np.full(solid.shape, np.nan)
    ux_imp[fixed] = 0.0
    uy_imp = ux_imp.copy()

    # Optional background image (path relative to the levels/ folder).
    # params["background_path"] is None when no background is given.
    bg_name = params.get('background')
    params['background_path'] = get_resource_path(join('levels', bg_name)) if bg_name else None

    # Optional character image (path relative to the levels/ folder).
    # params["character_path"] is None when no image is given (a default sprite is then used).
    char_name = params.get('character_image')
    params['character_path'] = get_resource_path(join('sample','data', char_name)) if char_name else None

    params['exclusion_mask'] = excluded   # boolean matrix, same shape as solid

    return params, solid, ux_imp, uy_imp, level_entry, level_exit

def with_defaults(params, defaults, path=""):
    """Fill in the missing (or empty) parameters of a dict with default values, recursively."""
    for key, default in defaults.items():
        if isinstance(default, dict):
            params[key] = with_defaults(params.get(key) or {}, default, path + key + ".")
        elif params.get(key) is None:
            params[key] = default
            print("Parameter '{}{}' not found in the level file, default value used: {}".format(path, key, default))
    return params


# ---PYGAME interface---
def play_level(level_name, default_paramf, has_next_level):
    """Build and run one level. Returns what the player asked when the level stopped: 'next' or None (quit)."""
    params, solid, ux_imp, uy_imp, level_entry, level_exit = load_level(level_name)
    default_params, default_solid, default_ux_imp, default_uy_imp,\
        default_entry, default_exit = load_level(default_paramf)
    params = with_defaults(params, default_params)
    ###### Grid size: deduced from the level image ######
    nx, ny = solid.shape

    ###### Performance / Speed / Size tuning ######
    screen_size = tuple(params["screen_size"])
    nbstep = int(params["nbstep"])

    ###### Simulation physical parameters ######
    sim = params["simulation"]
    damping = sim["damping"]
    fx = sim["fx"]
    fy = sim["fy"]
    f_attract_const = sim["f_attract_const"]
    max_stress_plot = sim["max_stress_plot"]
    f_transient_mag = sim["f_transient_mag"]
    f_transient_freq = sim["f_transient_freq"]
    character_weight = sim["character_weight"]

    ###### Damage model parameters ####
    dmg = params["damage"]
    tau_damage = dmg["tau_damage"]
    tau_damage_filter = dmg["tau_damage_filter"]
    damage_stress = dmg["damage_stress"]
    damage_stress_max = dmg["damage_stress_max"]

    # -----------  vvvvvv   DO NOT CHANGE  vvvvvvv  ---------------
    ###### Material parameters ######
    mat = params["material"]
    E = mat["E"]
    nu = mat["nu"]
    vol_mass = mat["vol_mass"]
    ratio = mat["ratio"]
    tau = mat["tau"]
    lm = mat["lm"]

    c_p = np.sqrt(E / ratio * (1 - nu) / (vol_mass * (1 + nu) * (1 - 2 * nu)))  # compression wave speed
    c_s = np.sqrt(E / ratio / (2 * (1 + nu)) / vol_mass)                        # shear wave speed

    dt = 0.9 * lm / c_p  # cp*dt/lm must stay < 1 for stability

    print('Sound speed * dt / lm ')
    print("Compression : {:.2f}".format(c_p * dt / lm))
    print("Shear : {:.2f}".format(c_s * dt / lm))

    elas_lambda = E * nu / (1 + nu) / (1 - 2 * nu)  # Elastic parameter. Do not touch
    elas_mu = E / 2 / (1 + nu)

    print("Niveau : {} ({} x {} éléments)".format(level_name, nx, ny))

    # The window (and its OpenGL context) is kept from one level to the next unless the size changes
    surface = pygame.display.get_surface()
    if surface is None or surface.get_size() != screen_size:
        pygame.display.set_mode(screen_size, pygame.OPENGL | pygame.DOUBLEBUF)
    ctx = moderngl.create_context()
    # Solver init
    solver = ElasticProblem(solid, elas_lambda, elas_mu, lm, ux_imp, uy_imp,
                                        is_explicit=True, vol_mass=vol_mass, dt=dt, ratio=ratio, tau=tau,
                                        damping=damping, gl_context=ctx)

    game = SimulationApp(solver, ctx, screen_size=screen_size, nbstep=nbstep,
                                          max_stress_plot=max_stress_plot,
                                          fx_grav=fx, fy_grav=fy, f_attract_const=f_attract_const,
                                          f_transient_mag=f_transient_mag, f_transient_freq=f_transient_freq,
                                          tau_damage=tau_damage, tau_damage_filter=tau_damage_filter,
                                          damage_stress=damage_stress, damage_stress_max=damage_stress_max,
                                          background_image=params.get("background_path"),
                                          par=params.get("par"), personal_best=params.get("personal_best"),
                                          gold=params.get("gold"),
                                          bar_max=params.get("bar_max"),
                                          character_image=params.get("character_path"),
                                          character_height=params.get("character_height"),
                                          character_weight=character_weight,
                                          level_entry=level_entry, level_exit=level_exit,
                                          level_file=params.get("level_path"),
                                          exclusion_mask=params.get("exclusion_mask"),
                                          has_next_level=has_next_level
                                          )
    game.run()
    action = game.exit_action

    # Release everything of this level while the OpenGL context is still alive (before another level
    # or another window is created)
    del game, solver, ctx
    gc.collect()
    return action