import argparse

import numpy as np

from animengine import CircularWalls, OrthographicCamera, Points, Scene, preview, render_video
from animengine.physics import (
    CircularBoundary,
    FixedStepper,
    ParticleSimulation,
    ParticleState,
    velocity_verlet,
)

SCENE_SIZE = (720, 720)
ASPECT_RATIO = SCENE_SIZE[0] / SCENE_SIZE[1]
VIEW_HEIGHT = 2.0
VIEW_WIDTH = VIEW_HEIGHT * ASPECT_RATIO
FPS = 60
STEPS_PER_FRAME = 1
PHYSICS_DT = 1.0 / (FPS * STEPS_PER_FRAME)
GRAVITY = (0.0, -1.0)

def build_animation() -> tuple[Scene, Points, ParticleSimulation, FixedStepper]:

    half_extent = np.array([VIEW_WIDTH, VIEW_HEIGHT]) / 2.0
    boundary = CircularBoundary(radius=0.9)
    
    positions = np.zeros((1, 2))
    velocities = np.zeros((1, 2))
    state = ParticleState(positions, velocities)

    simulation = ParticleSimulation(
        state,
        integrator=velocity_verlet,
        boundary=boundary,
        acceleration=lambda positions: np.broadcast_to(GRAVITY, positions.shape),
    )
    stepper = FixedStepper(simulation.step, PHYSICS_DT)
    
    camera = OrthographicCamera(width=VIEW_WIDTH, height=VIEW_HEIGHT)
    scene = Scene(
        size=SCENE_SIZE,
        camera=camera,
        background="#0B1A25",
    )
    scene.add(CircularWalls(
        boundary.radius, -half_extent, half_extent, center=boundary.center, color="#52677c",
    ))
    points = Points(state.positions, color="#ffffff", size=50.0)
    scene.add(points)
    
    return scene, points, simulation, stepper


def main() -> None:

    scene, points, simulation, stepper = build_animation()

    def update(_: float, dt: float) -> None:
        stepper.advance(dt)
        points.set_points(simulation.state.positions)


    preview(scene, update, title="Bouncing points")



if __name__ == "__main__":
    main()