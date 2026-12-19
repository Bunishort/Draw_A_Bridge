import sys
import os
import ctypes
from pathlib import Path

if sys.platform == "win32":
    os.environ["PYOPENGL_PLATFORM"] = "nt"
import pygame
import numpy as np
from context import sample
import moderngl

##TODO list
# Solid not uimp count. personal best updated in yaml file. Add rubber and destroyed to the count
# Levels win/lose mechanics : ants must go from left green to right green. THey follow the spider path. Each pixel visited by the spider attracts the ants
# Next : Ants. Entry/Exit. Gates at entry and exit. Ants displacements from potential from previous ants.
# Spider cross first to exit, leaving a big scent trail
# Drawing mechanics : keep freehand but add two points + chain path, with adjustable tension and up or down. Specific draw mode which can be toggled
# Spider movement only in simu mode. Start at leftest green, end at rightest green
# Score is better if path is shortest and wide (ant speed anf efficiency to be measured)
default_world = "world1.yaml"   # world file of the worlds/ folder: default parameter file + list of levels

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

def main():
    # Usage: python test_pygame.py [world_file] [first_level_number]
    world_name = sys.argv[1] if len(sys.argv) > 1 else default_world
    level_index = int(sys.argv[2]) - 1 if len(sys.argv) > 2 else 0

    pygame.init()
    world = sample.interface.load_world(world_name)
    print("World : {} ({} levels)".format(world_name, len(world['levels'])))

    # The game starts on the chosen level (the first one by default) and goes on while the player asks for the next one
    while 0 <= level_index < len(world['levels']):
        has_next_level = level_index + 1 < len(world['levels'])
        action = sample.interface.play_level(world['levels'][level_index], world['default_param_file'], has_next_level)
        if action == 'next' and has_next_level:
            level_index += 1
        else:
            break

    pygame.quit()


if __name__ == "__main__":
    main()