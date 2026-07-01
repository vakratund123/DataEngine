"""
Simulation Registry — maps simulation type names to simulation classes.
SimBuilderAgent uses this to instantiate environments dynamically.
"""
from simulations.warehouse_sim import WarehouseSim
from simulations.manipulation_sim import ManipulationSim

REGISTRY: dict = {
    "warehouse":     WarehouseSim,
    "manipulation":  ManipulationSim,
}

def get_simulation(sim_type: str, spec: dict):
    """Instantiate a simulation by type name."""
    sim_type = sim_type.lower().strip()
    if sim_type not in REGISTRY:
        raise ValueError(
            f"Unknown simulation type '{sim_type}'. "
            f"Available: {list(REGISTRY.keys())}"
        )
    return REGISTRY[sim_type](spec)

def list_simulations() -> list[str]:
    return list(REGISTRY.keys())
