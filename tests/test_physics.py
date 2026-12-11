import numpy as np
import pytest

from animengine.physics import (
    CircularBoundary,
    CircularWallCollision,
    FixedStepper,
    ParticleSimulation,
    ParticleState,
    RectangularBoundary,
    WallCollision,
    forward_euler,
    velocity_verlet,
)

INTEGRATORS = (forward_euler, velocity_verlet)


def gravity(positions):
    return np.broadcast_to((0.0, -10.0), positions.shape)


@pytest.mark.parametrize(
    "boundary",
    [RectangularBoundary((-10, 0), (10, 10)), CircularBoundary(1, center=(0, 1))],
)
def test_gravity_resolves_impact_time_and_remaining_flight(boundary):
    events = []
    state = ParticleState([[0, 1]], [[0, 0]])
    simulation = ParticleSimulation(state, acceleration=gravity, boundary=boundary,
                                    on_collision=events.append)
    simulation.step(1)
    hit = np.sqrt(0.2)
    remaining = 1 - hit
    assert state.positions[0, 1] == pytest.approx(10 * hit * remaining - 5 * remaining**2,
                                                  abs=1e-10)
    assert state.velocities[0, 1] == pytest.approx(10 * hit - 10 * remaining, abs=1e-10)
    assert len(events) == 1
    assert events[0].time == pytest.approx(hit, abs=1e-10)
    assert events[0].speed == pytest.approx(10 * hit, abs=1e-10)


@pytest.mark.parametrize(
    "boundary",
    [RectangularBoundary((-10, 0), (10, 10)), CircularBoundary(1, center=(0, 1))],
)
def test_euler_gravity_impact_approximates_analytical_motion(boundary):
    events = []
    state = ParticleState([[0, 1]], [[0, 0]])
    simulation = ParticleSimulation(state, acceleration=gravity, integrator=forward_euler,
                                    boundary=boundary, on_collision=events.append)
    simulation.step(1)
    hit = np.sqrt(0.2)
    remaining = 1 - hit
    assert state.positions[0, 1] == pytest.approx(10 * hit * remaining - 5 * remaining**2,
                                                  abs=0.03)
    assert state.velocities[0, 1] == pytest.approx(10 * hit - 10 * remaining, abs=0.05)
    assert events[0].time == pytest.approx(hit, abs=0.003)


@pytest.mark.parametrize(
    ("boundary", "position"),
    [(RectangularBoundary((-1, 0), (1, 2)), (0, 0)),
     (CircularBoundary(1), (0, -1))],
)
def test_gravity_holds_resting_particle_on_wall(boundary, position):
    state = ParticleState([position], [[0, 0]])
    events = []
    simulation = ParticleSimulation(state, acceleration=gravity, boundary=boundary,
                                    on_collision=events.append)
    simulation.step(1)
    np.testing.assert_allclose(state.positions, [position], atol=1e-10)
    np.testing.assert_allclose(state.velocities, [[0, 0]], atol=1e-10)
    assert events == []


@pytest.mark.parametrize(
    ("boundary", "position"),
    [(RectangularBoundary((-1, 0), (1, 2)), (0, 1e-11)),
     (CircularBoundary(1), (0, -1 + 1e-11))],
)
def test_nearby_stationary_particle_falls_and_bounces_instead_of_sticking(boundary, position):
    state = ParticleState([position], [[0, 0]])
    events = []
    simulation = ParticleSimulation(state, acceleration=gravity, boundary=boundary,
                                    on_collision=events.append)
    simulation.step(2e-6)
    assert len(events) == 1
    assert events[0].speed > 0
    assert state.velocities[0, 1] > 0


def test_small_circular_boundary_does_not_treat_interior_as_contact():
    radius = 1e-16
    state = ParticleState([[0, -radius / 2]], [[0, 0]])
    events = []
    simulation = ParticleSimulation(state, acceleration=gravity, boundary=CircularBoundary(radius),
                                    on_collision=events.append)
    simulation.step(4e-9)
    assert len(events) == 1
    assert events[0].time == pytest.approx(np.sqrt(radius / 10), rel=1e-8)
    assert state.velocities[0, 1] > 0


def test_gravity_circle_sliding_contact_stays_on_wall_and_conserves_energy():
    state = ParticleState([[0, -1]], [[2, 0]])
    simulation = ParticleSimulation(state, acceleration=gravity, boundary=CircularBoundary(1))
    initial_energy = (
        0.5 * np.dot(state.velocities[0], state.velocities[0]) + 10 * state.positions[0, 1]
    )
    for _ in range(120):
        simulation.step(1 / 240)
    assert state.positions[0, 0] > 0.2
    assert np.linalg.norm(state.positions[0]) == pytest.approx(1, abs=1e-9)
    assert np.dot(state.positions[0], state.velocities[0]) == pytest.approx(0, abs=1e-9)
    energy = 0.5 * np.dot(state.velocities[0], state.velocities[0]) + 10 * state.positions[0, 1]
    assert energy == pytest.approx(initial_energy, abs=1e-3)


def test_circle_contact_releases_when_gravity_pulls_inward():
    states = [ParticleState([[1, 0]], [[0, 1]]) for _ in range(2)]
    simulations = [
        ParticleSimulation(state, acceleration=gravity, boundary=CircularBoundary(1))
        for state in states
    ]
    simulations[0].step(0.5)
    for _ in range(1200):
        simulations[1].step(0.5 / 1200)
    assert np.linalg.norm(states[0].positions[0]) < 0.99999
    np.testing.assert_allclose(states[0].positions, states[1].positions, atol=1e-4)
    np.testing.assert_allclose(states[0].velocities, states[1].velocities, atol=2e-3)


def test_fast_circle_sliding_contact_uses_sufficiently_small_steps():
    state = ParticleState([[1, 0]], [[0, 100]])
    simulation = ParticleSimulation(state, acceleration=lambda positions: np.zeros_like(positions),
                                    boundary=CircularBoundary(1))
    simulation.step(0.1)
    np.testing.assert_allclose(state.positions[0], [np.cos(10), np.sin(10)], atol=0.002)
    assert np.linalg.norm(state.velocities[0]) == pytest.approx(100, abs=0.02)


def test_rectangular_particle_slides_along_floor_and_bounces_off_side():
    state = ParticleState([[0, 0]], [[2, 0]])
    events = []
    simulation = ParticleSimulation(
        state, acceleration=gravity, boundary=RectangularBoundary((-1, 0), (1, 2)),
        on_collision=events.append,
    )
    simulation.step(0.75)
    np.testing.assert_allclose(state.positions, [[0.5, 0]], atol=1e-10)
    np.testing.assert_allclose(state.velocities, [[-2, 0]], atol=1e-10)
    assert len(events) == 1
    assert events[0].time == pytest.approx(0.5, abs=1e-10)
    assert events[0].axis == 0


def test_acceleration_corner_hit_reflects_both_axes():
    state = ParticleState([[0, 0]], [[1, 1]])
    events = []
    simulation = ParticleSimulation(
        state, acceleration=lambda positions: np.broadcast_to((2, 2), positions.shape),
        boundary=RectangularBoundary((-2, -2), (1, 1)), on_collision=events.append,
    )
    simulation.step(0.7)
    assert len(events) == 2
    hit = (np.sqrt(5) - 1) / 2
    assert [event.time for event in events] == pytest.approx([hit, hit], abs=1e-10)
    assert [event.axis for event in events] == [0, 1]
    np.testing.assert_allclose(state.velocities, [[-(1 + 2 * hit) + 2 * (0.7 - hit)] * 2],
                               atol=1e-10)


@pytest.mark.parametrize(
    "boundary",
    [RectangularBoundary((-1, -1), (1, 1)), CircularBoundary(1)],
)
def test_position_dependent_forces_match_smaller_steps_with_impact(boundary):
    states = [ParticleState([[0, 0.5]], [[2.3, -1]]) for _ in range(2)]
    events = [[], []]

    def acceleration(positions):
        return -2 * positions + [0, -3]

    simulations = [
        ParticleSimulation(state, acceleration=acceleration, boundary=boundary,
                           on_collision=event_list.append)
        for state, event_list in zip(states, events, strict=True)
    ]
    simulations[0].step(0.7)
    for _ in range(1400):
        simulations[1].step(0.0005)
    assert events[0] and len(events[0]) == len(events[1])
    np.testing.assert_allclose(states[0].positions, states[1].positions, atol=5e-5)
    np.testing.assert_allclose(states[0].velocities, states[1].velocities, atol=5e-5)
    assert [event.time for event in events[0]] == pytest.approx(
        [event.time for event in events[1]], abs=5e-5
    )


def test_coupled_acceleration_remains_synchronized_at_particle_impacts():
    states = [ParticleState([[0.7, 0], [-0.5, 0]], [[2, 0], [0.2, 0]])
              for _ in range(2)]

    def acceleration(positions):
        return positions[::-1] - positions

    events = [[], []]
    simulations = [
        ParticleSimulation(state, acceleration=acceleration,
                           boundary=RectangularBoundary((-1, -1), (1, 1)),
                           on_collision=event_list.append)
        for state, event_list in zip(states, events, strict=True)
    ]
    simulations[0].step(0.5)
    for _ in range(1000):
        simulations[1].step(0.0005)
    assert events[0] and len(events[0]) == len(events[1])
    np.testing.assert_allclose(states[0].positions, states[1].positions, atol=1e-5)
    np.testing.assert_allclose(states[0].velocities, states[1].velocities, atol=1e-5)


@pytest.mark.parametrize(
    "boundary",
    [RectangularBoundary((-0.5, -0.5), (0.5, 0.5)), CircularBoundary(0.5)],
)
def test_acceleration_detects_collision_when_endpoint_returns_inside(boundary):
    state = ParticleState([[0, 0]], [[1000, 0]])
    events = []

    def acceleration(positions):
        return np.broadcast_to((-500000, 0), positions.shape)

    simulation = ParticleSimulation(state, acceleration=acceleration, boundary=boundary,
                                    on_collision=events.append)
    simulation.step(0.004)
    assert events
    assert events[0].time == pytest.approx((1000 - np.sqrt(500000)) / 500000)
    boundary.validate_positions(state.positions)


@pytest.mark.parametrize(
    "boundary",
    [RectangularBoundary((-1, -1), (1, 1)), CircularBoundary(1)],
)
def test_acceleration_tangent_touch_does_not_create_spurious_impact(boundary):
    state = ParticleState([[0, 0]], [[1000, 0]])
    events = []

    def acceleration(positions):
        return np.broadcast_to((-500000, 0), positions.shape)

    simulation = ParticleSimulation(state, acceleration=acceleration, boundary=boundary,
                                    on_collision=events.append)
    simulation.step(0.004)
    assert events == []
    np.testing.assert_allclose(state.positions, [[0, 0]], atol=1e-8)
    np.testing.assert_allclose(state.velocities, [[-1000, 0]], atol=1e-8)


@pytest.mark.parametrize(
    ("boundary", "event_type"),
    [(RectangularBoundary((-1, -1), (1, 1)), WallCollision),
     (CircularBoundary(1), CircularWallCollision)],
)
@pytest.mark.parametrize("collect_collisions", [False, True])
def test_boundary_resolve_step_interface(boundary, event_type, collect_collisions):
    positions = np.array([[0.0, 0.0]])
    endpoints = np.array([[1.5, 0.0]])
    velocities = np.array([[1.5, 0.0]])
    resolved, reflected, events = boundary.resolve_step(
        positions, endpoints, velocities, 1.0, 2.0, collect_collisions,
    )
    np.testing.assert_allclose(resolved, [[0.5, 0]])
    np.testing.assert_allclose(reflected, [[-1.5, 0]])
    np.testing.assert_array_equal(positions, [[0, 0]])
    np.testing.assert_array_equal(endpoints, [[1.5, 0]])
    np.testing.assert_array_equal(velocities, [[1.5, 0]])
    if collect_collisions:
        assert len(events) == 1
        assert isinstance(events[0], event_type)
        assert events[0].time == pytest.approx(2 + 2 / 3)
    else:
        assert events == []


@pytest.mark.parametrize("boundary", [RectangularBoundary((-1, -1), (1, 1)), CircularBoundary(1)])
def test_boundary_resolve_step_rejects_invalid_time_and_shapes(boundary):
    positions = np.array([[0.0, 0.0]])
    with pytest.raises(ValueError, match="dt"):
        boundary.resolve_step(positions, positions, positions, 0.0, 0.0)
    with pytest.raises(ValueError, match="match"):
        boundary.resolve_step(positions, np.empty((0, 2)), positions, 1.0, 0.0)


def test_simulation_calls_boundary_resolve_step():
    class CustomBoundary(RectangularBoundary):
        def resolve_step(
            self, positions, endpoints, velocities, dt, start_time, collect_collisions=False,
        ):
            return endpoints + [0, 0.25], velocities, []

    state = ParticleState([[0, 0]], [[1, 0]])
    simulation = ParticleSimulation(state, boundary=CustomBoundary((-1, -1), (1, 1)))
    simulation.step(0.25)
    np.testing.assert_allclose(state.positions, [[0.25, 0.25]])


@pytest.mark.parametrize("integrator", INTEGRATORS)
def test_force_free_motion_and_zero_dt(integrator):
    state = ParticleState([[0, 1], [1, -1]], [[2, -3], [-1, 0.5]])
    simulation = ParticleSimulation(state, integrator=integrator)
    positions = state.positions
    velocities = state.velocities
    simulation.step(0)
    assert np.array_equal(positions, [[0, 1], [1, -1]])
    simulation.step(0.5)
    assert positions is state.positions
    assert velocities is state.velocities
    assert np.allclose(positions, [[1, -0.5], [0.5, -0.75]])
    assert np.allclose(velocities, [[2, -3], [-1, 0.5]])
    assert np.all(state.accelerations == 0)


@pytest.mark.parametrize(
    ("integrator", "expected_position", "expected_velocity"),
    [(forward_euler, 1.0, -0.1), (velocity_verlet, 0.995, -0.09975)],
)
def test_integrators_with_position_dependent_acceleration(
    integrator, expected_position, expected_velocity
):
    state = ParticleState([[1, 0]], [[0, 0]])
    simulation = ParticleSimulation(state, acceleration=lambda positions: -positions,
                                    integrator=integrator)
    assert np.allclose(state.accelerations, [[-1, 0]])
    simulation.step(0.1)
    assert state.positions[0, 0] == pytest.approx(expected_position)
    assert state.velocities[0, 0] == pytest.approx(expected_velocity)
    assert np.allclose(state.accelerations, -state.positions)


@pytest.mark.parametrize("integrator", INTEGRATORS)
@pytest.mark.parametrize(
    ("position", "velocity", "dt", "expected_position", "expected_velocity"),
    [
        ([0, 0], [1, 0], 1, [1, 0], [-1, 0]),
        ([0, 0], [-1, 0], 1, [-1, 0], [1, 0]),
        ([0, 0], [0, 1], 1, [0, 1], [0, -1]),
        ([0, 0], [0, -1], 1, [0, -1], [0, 1]),
        ([0, 0], [1, 1], 1.25, [0.75, 0.75], [-1, -1]),
        ([0, 0], [1, -1], 7.25, [-0.75, 0.75], [1, -1]),
        ([1, 0], [1, 0], 0.25, [0.75, 0], [-1, 0]),
        ([-1, 0], [-1, 0], 0.25, [-0.75, 0], [1, 0]),
        ([1, 0], [-1, 0], 0.25, [0.75, 0], [-1, 0]),
    ],
)
def test_elastic_walls(integrator, position, velocity, dt, expected_position, expected_velocity):
    state = ParticleState([position], [velocity])
    simulation = ParticleSimulation(state, integrator=integrator,
                                    boundary=RectangularBoundary((-1, -1), (1, 1)))
    simulation.step(dt)
    assert np.allclose(state.positions, [expected_position])
    assert np.allclose(state.velocities, [expected_velocity])
    assert np.linalg.norm(state.velocities) == pytest.approx(np.linalg.norm(velocity))


def test_walls_recompute_acceleration_at_reflected_position():
    state = ParticleState([[0.9, 0]], [[1, 0]])
    simulation = ParticleSimulation(
        state, acceleration=lambda positions: -positions, integrator=velocity_verlet,
        boundary=RectangularBoundary((-1, -1), (1, 1)),
    )
    simulation.step(0.3)
    assert state.positions[0, 0] < 1
    assert state.velocities[0, 0] < 0
    assert np.allclose(state.accelerations, -state.positions)


@pytest.mark.parametrize("integrator", INTEGRATORS)
def test_many_bounces_match_smaller_steps(integrator):
    boundary = RectangularBoundary((-2, 1), (1, 5))
    states = [ParticleState([[0, 2]], [[-7, 11]]) for _ in range(2)]
    simulations = [
        ParticleSimulation(state, integrator=integrator, boundary=boundary) for state in states
    ]
    simulations[0].step(3.0)
    for _ in range(300):
        simulations[1].step(0.01)
    assert np.allclose(states[0].positions, states[1].positions, atol=1e-12)
    assert np.allclose(states[0].velocities, states[1].velocities, atol=1e-12)


def test_wall_events_report_all_impacts_in_time_order():
    events = []
    state = ParticleState([[0, 0], [0, 0]], [[2, 0], [0, -1]])
    simulation = ParticleSimulation(
        state, boundary=RectangularBoundary((-1, -1), (1, 1)), on_collision=events.append,
    )
    simulation.step(3)
    assert [event.time for event in events] == pytest.approx([0.5, 1, 1.5, 2.5, 3])
    assert [(event.particle, event.axis, event.side) for event in events] == [
        (0, 0, "upper"), (1, 1, "lower"), (0, 0, "lower"),
        (0, 0, "upper"), (1, 1, "upper"),
    ]
    assert [event.speed for event in events] == pytest.approx([2, 1, 2, 2, 1])
    assert [event.position for event in events] == pytest.approx([
        (1, 0), (0, -1), (-1, 0), (1, 0), (0, 1),
    ])


def test_corner_events_and_wall_start_do_not_duplicate_end_hits():
    events = []
    state = ParticleState([[0, 0]], [[1, 1]])
    simulation = ParticleSimulation(
        state, boundary=RectangularBoundary((-1, -1), (1, 1)), on_collision=events.append,
    )
    simulation.step(1)
    simulation.step(0.25)
    assert [(event.time, event.axis, event.side) for event in events] == [
        (1, 0, "upper"), (1, 1, "upper"),
    ]
    assert all(event.position == (1, 1) for event in events)

    events.clear()
    outward = ParticleSimulation(
        ParticleState([[1, 0]], [[1, 0]]),
        boundary=RectangularBoundary((-1, -1), (1, 1)), on_collision=events.append,
    )
    outward.step(0.5)
    assert len(events) == 1
    assert events[0].time == 0
    assert events[0].side == "upper"


def test_collision_event_times_match_subdivided_free_motion():
    events = [[], []]
    simulations = [
        ParticleSimulation(
            ParticleState([[0, 0]], [[3, -2]]),
            boundary=RectangularBoundary((-1, -1), (1, 1)),
            on_collision=event_list.append,
        )
        for event_list in events
    ]
    simulations[0].step(2.0)
    for _ in range(20):
        simulations[1].step(0.1)
    assert len(events[0]) == len(events[1])
    for whole, subdivided in zip(*events, strict=True):
        assert whole.time == pytest.approx(subdivided.time)
        assert whole.position == pytest.approx(subdivided.position)
        assert (whole.axis, whole.side, whole.speed) == pytest.approx(
            (subdivided.axis, subdivided.side, subdivided.speed)
        )


@pytest.mark.parametrize("integrator", INTEGRATORS)
def test_circular_oblique_impact_reflects_and_preserves_remaining_motion(integrator):
    events = []
    state = ParticleState([[2, 0.5]], [[1, 0]])
    simulation = ParticleSimulation(
        state, integrator=integrator, boundary=CircularBoundary(1, center=(2, 0)),
        on_collision=events.append,
    )
    simulation.step(1)
    hit_x = np.sqrt(0.75)
    reflected = np.array([-0.5, -hit_x])
    np.testing.assert_allclose(state.positions[0], [2 + hit_x, 0.5] + reflected * (1 - hit_x))
    np.testing.assert_allclose(state.velocities[0], reflected)
    assert len(events) == 1
    event = events[0]
    assert isinstance(event, CircularWallCollision)
    assert event.time == pytest.approx(hit_x)
    assert event.position == pytest.approx((2 + hit_x, 0.5))
    assert event.normal == pytest.approx((hit_x, 0.5))
    assert event.speed == pytest.approx(hit_x)


@pytest.mark.parametrize("integrator", INTEGRATORS)
def test_circular_multiple_impacts_match_subdivided_steps(integrator):
    events = [[], []]
    states = [ParticleState([[0.2, 0.3]], [[2.3, -1.7]]) for _ in range(2)]
    simulations = [
        ParticleSimulation(
            state, integrator=integrator, boundary=CircularBoundary(1),
            on_collision=event_list.append,
        )
        for state, event_list in zip(states, events, strict=True)
    ]
    simulations[0].step(3)
    for _ in range(300):
        simulations[1].step(0.01)
    np.testing.assert_allclose(states[0].positions, states[1].positions, atol=1e-12)
    np.testing.assert_allclose(states[0].velocities, states[1].velocities, atol=1e-12)
    assert len(events[0]) > 1
    assert len(events[0]) == len(events[1])
    for whole, subdivided in zip(*events, strict=True):
        assert whole.time == pytest.approx(subdivided.time, abs=1e-12)
        assert whole.position == pytest.approx(subdivided.position, abs=1e-12)
        assert whole.normal == pytest.approx(subdivided.normal, abs=1e-12)


def test_circular_exact_wall_hits_and_outward_wall_start():
    events = []
    state = ParticleState([[0, 0]], [[1, 0]])
    simulation = ParticleSimulation(state, boundary=CircularBoundary(1),
                                    on_collision=events.append)
    simulation.step(1)
    simulation.step(0.25)
    np.testing.assert_allclose(state.positions, [[0.75, 0]])
    np.testing.assert_allclose(state.velocities, [[-1, 0]])
    assert [event.time for event in events] == pytest.approx([1])

    events.clear()
    outward = ParticleSimulation(ParticleState([[1, 0]], [[1, 0]]),
                                 boundary=CircularBoundary(1), on_collision=events.append)
    outward.step(0.25)
    assert events[0].time == 0
    np.testing.assert_allclose(outward.state.positions, [[0.75, 0]])


def test_circular_collision_events_are_ordered_across_particles():
    events = []
    simulation = ParticleSimulation(
        ParticleState([[0, 0], [0, 0]], [[1, 0], [0, 2]]),
        boundary=CircularBoundary(1), on_collision=events.append,
    )
    simulation.step(1)
    assert [event.time for event in events] == pytest.approx([0.5, 1])
    assert [event.particle for event in events] == [1, 0]


def test_circular_boundary_validates_and_supports_empty_state():
    for radius in (0, -1, np.inf, np.nan):
        with pytest.raises(ValueError):
            CircularBoundary(radius)
    with pytest.raises(ValueError):
        CircularBoundary(1, center=(0, np.nan))
    with pytest.raises(ValueError, match="inside"):
        ParticleSimulation(ParticleState([[1.1, 0]], [[0, 0]]), boundary=CircularBoundary(1))
    empty = ParticleState(np.empty((0, 2)), np.empty((0, 2)))
    ParticleSimulation(empty, boundary=CircularBoundary(1)).step(1)
    assert empty.positions.shape == (0, 2)


def test_circular_tangent_wall_start_fails_without_mutating_state():
    state = ParticleState([[1, 0]], [[0, 1]])
    simulation = ParticleSimulation(state, boundary=CircularBoundary(1))
    with pytest.raises(ValueError, match="tangential"):
        simulation.step(1)
    np.testing.assert_array_equal(state.positions, [[1, 0]])
    assert simulation.time == 0


def test_circular_boundary_recomputes_acceleration_after_impact():
    state = ParticleState([[0.9, 0]], [[1, 0]])
    simulation = ParticleSimulation(state, acceleration=lambda positions: -positions,
                                    boundary=CircularBoundary(1))
    simulation.step(0.3)
    assert state.velocities[0, 0] < 0
    np.testing.assert_allclose(state.accelerations, -state.positions)


def test_particle_state_copies_inputs_and_supports_empty_arrays():
    positions = np.array([[0, 0]], dtype=np.float32)
    state = ParticleState(positions, [[1, 2]])
    positions[0, 0] = 4
    assert state.positions.dtype == np.float64
    assert state.positions[0, 0] == 0
    empty = ParticleState(np.empty((0, 2)), np.empty((0, 2)))
    ParticleSimulation(empty, boundary=RectangularBoundary((-1, -1), (1, 1))).step(1)
    assert empty.positions.shape == (0, 2)


@pytest.mark.parametrize(
    ("positions", "velocities"),
    [([1, 2], [[1, 2]]), ([[1, 2]], [[1, 2, 3]]), ([[float("nan"), 0]], [[0, 0]])],
)
def test_invalid_particle_states(positions, velocities):
    with pytest.raises(ValueError):
        ParticleState(positions, velocities)


@pytest.mark.parametrize("dt", [-1, float("nan"), float("inf")])
def test_invalid_step_does_not_change_state(dt):
    state = ParticleState([[0, 0]], [[1, 0]])
    simulation = ParticleSimulation(state)
    with pytest.raises(ValueError, match="dt"):
        simulation.step(dt)
    assert np.array_equal(state.positions, [[0, 0]])


def test_invalid_boundary_and_outside_initial_position():
    with pytest.raises(ValueError):
        RectangularBoundary((1, 0), (0, 1))
    with pytest.raises(ValueError, match="inside"):
        ParticleSimulation(ParticleState([[2, 0]], [[0, 0]]),
                           boundary=RectangularBoundary((-1, -1), (1, 1)))


def test_invalid_acceleration_is_reported_without_mutating_state():
    state = ParticleState([[0, 0]], [[1, 0]])
    simulation = ParticleSimulation(state)
    simulation.acceleration = lambda positions: np.full_like(positions, np.nan)
    with pytest.raises(ValueError, match="acceleration"):
        simulation.step(1)
    assert np.array_equal(state.positions, [[0, 0]])
    assert np.array_equal(state.velocities, [[1, 0]])


def test_invalid_acceleration_at_end_of_step_does_not_mutate_state():
    state = ParticleState([[0, 0]], [[1, 0]])

    def acceleration(positions):
        if positions[0, 0] > 0:
            return np.full_like(positions, np.nan)
        return np.zeros_like(positions)

    simulation = ParticleSimulation(state, acceleration=acceleration)
    with pytest.raises(ValueError, match="acceleration"):
        simulation.step(1)
    assert np.array_equal(state.positions, [[0, 0]])
    assert np.array_equal(state.velocities, [[1, 0]])
    assert np.array_equal(state.accelerations, [[0, 0]])


def test_fixed_stepper_retains_remainder_and_matches_variable_elapsed_times():
    fixed_calls = []
    variable_calls = []
    fixed = FixedStepper(fixed_calls.append, 0.1)
    variable = FixedStepper(variable_calls.append, 0.1)
    assert fixed.advance(0) == 0
    for _ in range(10):
        fixed.advance(0.1)
    for elapsed in (0.03, 0.22, 0.01, 0.34, 0.4):
        variable.advance(elapsed)
    assert fixed_calls == variable_calls == [0.1] * 10
    assert variable.remainder == pytest.approx(0, abs=1e-12)


@pytest.mark.parametrize("dt", [0, -1, float("nan"), float("inf")])
def test_fixed_stepper_rejects_bad_step_sizes(dt):
    with pytest.raises(ValueError):
        FixedStepper(lambda _: None, dt)


@pytest.mark.parametrize("elapsed", [-1, float("nan"), float("inf")])
def test_fixed_stepper_rejects_bad_elapsed_time(elapsed):
    stepper = FixedStepper(lambda _: None, 0.1)
    with pytest.raises(ValueError):
        stepper.advance(elapsed)
    assert stepper.remainder == 0


def test_fixed_stepper_rejects_unrepresentable_subtraction():
    calls = []
    stepper = FixedStepper(calls.append, 1e-300)
    with pytest.raises(ValueError, match="too small"):
        stepper.advance(1.0)
    assert calls == []
