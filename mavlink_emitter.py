"""
Module to interact with MAVLink for receiving GPS data and sending detection telemetry.
"""
from pymavlink import mavutil
import time
import logging

class MAVLinkEmitter:
    """
    Handles communication with an autopilot via MAVLink.
    """
    
    def __init__(self, connection_string: str):
        """
        Initialize the MAVLink connection.

        Args:
            connection_string (str): Connection string, e.g., '/dev/ttyAMA0,57600' or 'udp:127.0.0.1:14550'
        """
        logging.info(f"Connecting to MAVLink via {connection_string}...")
        try:
            self.master = mavutil.mavlink_connection(connection_string)
            self.master.wait_heartbeat(timeout=10)
            logging.info("MAVLink heartbeat received!")
        except Exception as e:
            logging.error(f"Failed to connect to MAVLink: {e}")
            self.master = None
        
        self.latest_lat = 0.0
        self.latest_lon = 0.0
        self.latest_alt = 0.0

    def get_gps(self) -> tuple:
        """
        Reads the latest GPS_RAW_INT message from the vehicle.

        Returns:
            tuple: (latitude (float), longitude (float), altitude (float)) in degrees and meters.
        """
        if not self.master:
            return self.latest_lat, self.latest_lon, self.latest_alt
            
        try:
            msg = self.master.recv_match(type='GPS_RAW_INT', blocking=False)
            if msg:
                # lat and lon are in 1e7 degrees, alt is in mm
                self.latest_lat = msg.lat / 1e7
                self.latest_lon = msg.lon / 1e7
                self.latest_alt = msg.alt / 1000.0
        except Exception as e:
            logging.error(f"Error receiving GPS data: {e}")
            
        return self.latest_lat, self.latest_lon, self.latest_alt

    def emit(self, detections: list, gps_lat: float, gps_lon: float, frame_id: int):
        """
        Sends detections to the ground station via MAVLink STATUSTEXT and NAMED_VALUE_FLOAT.

        Args:
            detections (list): List of Detection namedtuples.
            gps_lat (float): Current vehicle latitude.
            gps_lon (float): Current vehicle longitude.
            frame_id (int): Current frame identifier.
        """
        if not self.master:
            return
            
        for det in detections:
            # Format text: "DET:{class_name}:{confidence:.2f}:lat={gps_lat:.6f}:lon={gps_lon:.6f}"
            text = f"DET:{det.class_name}:{det.confidence:.2f}:lat={gps_lat:.6f}:lon={gps_lon:.6f}"
            
            try:
                # Send STATUSTEXT (severity 6 is MAV_SEVERITY_INFO)
                self.master.mav.statustext_send(
                    mavutil.mavlink.MAV_SEVERITY_INFO,
                    text.encode('utf-8')
                )
                
                # Send NAMED_VALUE_FLOAT for confidence mapping
                # name max 10 chars
                name = f"det_{det.class_id}"[:10].encode('utf-8')
                self.master.mav.named_value_float_send(
                    time.time_ns() // 1000000, # time_boot_ms
                    name,
                    det.confidence
                )
            except Exception as e:
                logging.error(f"Error emitting detection data: {e}")
