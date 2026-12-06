import sys
import os
import yaml
import ctypes
from pathlib import Path

if sys.platform == "win32":
    os.environ["PYOPENGL_PLATFORM"] = "nt"
import pygame
import numpy as np
from context import sample
import moderngl

##TODO list
# Transient force : separate x and y directions, button to activate (or activate along gravity ??). Apply only on green solid ?
# Solid not uimp count. Referend count for each level and personal best updated in yaml file
# Levels win/lose mechanics : lose if initial bricks are broken, win if it can withstand gravity for 10 sec
# Next : Ants. Entry/Exit. Gates at entry and exit. Ants displacements from potential from previous ants.
# Ants go back to entry if exit is closed following their initial path ??? Meh, it would need a lot of memory.
# Spider cross first to exit, leaving a big scent trail
# Drawing mechanics : keep freehand but add two points + chain path, with adjustable tension and up or down. Spider movements.
default_level = "level5.yaml"
default_param_file = "level1.yaml"

#Import libGL
if sys.platform.startswith('linux'):
    try:
        ctypes.CDLL('libGL.so')
    except OSError:
        try:
            # force change runtime
            ctypes.CDLL('libGL.so.1', mode=ctypes.RTLD_GLOBAL)
        except OSError:
            pass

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
def main():
    level_name = sys.argv[1] if len(sys.argv) > 1 else default_level
    default_paramf = sys.argv[2] if len(sys.argv) > 2 else default_param_file

    pygame.init()

    params, solid, ux_imp, uy_imp = sample.interface.load_level(level_name)
    default_params, default_solid, default_ux_imp, default_uy_imp = sample.interface.load_level(default_paramf)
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

    pygame.display.set_mode(screen_size, pygame.OPENGL | pygame.DOUBLEBUF)
    ctx = moderngl.create_context()
    # Solver init
    solver = sample.core.ElasticProblem(solid, elas_lambda, elas_mu, lm, ux_imp, uy_imp,
                                        is_explicit=True, vol_mass=vol_mass, dt=dt, ratio=ratio, tau=tau,
                                        damping=damping, gl_context=ctx)

    game = sample.interface.SimulationApp(solver, ctx, screen_size=screen_size, nbstep=nbstep,
                                          max_stress_plot=max_stress_plot,
                                          fx_grav=fx, fy_grav=fy, f_attract_const=f_attract_const,
                                          f_transient_mag=f_transient_mag, f_transient_freq=f_transient_freq,
                                          tau_damage=tau_damage, tau_damage_filter=tau_damage_filter,
                                          damage_stress=damage_stress, damage_stress_max=damage_stress_max,
                                          background_image=params.get("background_path"),
                                          par=params.get("par"), personal_best=params.get("personal_best"),
                                          bar_max=params.get("bar_max"),
                                          character_image=params.get("character_path"),
                                          character_height=params.get("character_height"),
                                          character_weight=character_weight
                                          )
    game.run()

    pygame.quit()


if __name__ == "__main__":
    main()