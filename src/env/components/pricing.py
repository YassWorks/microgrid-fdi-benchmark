import numpy as np

def generate_price(time:float) -> float:
    """
    Generate synthetic electricity price data based on time of day.
        The price follows a pattern with higher prices during peak hours (evening) and lower prices during off-peak hours (night and early morning).
        The price is influenced by a base level (=0.2) and a multiplier during peak hours (=1.5).
    
        Next TODO : integrating real price data from an API for more accurate simulations.
    """
    peak = time in range(18, 23) # Assume peak hours are from 6 PM to 11 PM
    base_price = 0.2  # Base price per kWh
    peak_multiplier = 1.5  # Price multiplier during peak hours
    if peak:
        base_price *= peak_multiplier
    # Add some random fluctuation to the price with normal distribution
    price = base_price + np.random.normal(0, 0.05)
    return max(0.1, price)  # Ensure price doesn't go below a minimum threshold

        
