"""
TensorDEM: Servo Control for Confining Pressure
Fixes m6521 defect: ensures servo reaches target pressure.
"""
import numpy as np

class ServoController:
    """PID-like servo for confining pressure control."""
    
    def __init__(self, Kp: float = 100.0, Ki: float = 10.0, Kd: float = 0.0):
        self.Kp = Kp
        self.Ki = Ki
        self.Kd = Kd
        self.error_integral = 0.0
        self.prev_error = 0.0
        self.target_pressure = 0.0
        self.current_pressure = 0.0
    
    def update(self, target_pressure: float, current_pressure: float, dt: float) -> float:
        """
        Calculate wall velocity correction to maintain confining pressure.
        
        Args:
            target_pressure: Target confining pressure (Pa)
            current_pressure: Current measured pressure (Pa)
            dt: Time step (s)
            
        Returns:
            Velocity correction (m/s)
        """
        self.target_pressure = target_pressure
        self.current_pressure = current_pressure
        
        error = target_pressure - current_pressure
        self.error_integral += error * dt
        error_derivative = (error - self.prev_error) / dt if dt > 0 else 0
        
        # PID control
        correction = self.Kp * error + self.Ki * self.error_integral + self.Kd * error_derivative
        
        self.prev_error = error
        
        # Clamp correction to prevent instability
        max_velocity = 1.0  # m/s
        return np.clip(correction, -max_velocity, max_velocity)
    
    def reset(self):
        """Reset servo state."""
        self.error_integral = 0.0
        self.prev_error = 0.0
