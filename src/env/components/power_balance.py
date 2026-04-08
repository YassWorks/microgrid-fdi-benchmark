def compute_balance(power_generation: float, power_consumption: float) -> float:
    """
    Compute the power balance in the microgrid.

    Parameters:
    - power_generation: Total power generated (in kW)
    - power_consumption: Total power consumed (in kW)

    Returns:
    - balance: The difference between generation and consumption (in kW)
    """
    balance = power_generation - power_consumption
    return balance
