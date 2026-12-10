"""rocketrt: real-time rocket localisation in backlit / overexposed video.

Per frame: read -> exposure analysis -> YOLO-seg detection -> axis geometry -> tracking -> render -> write.
"""
