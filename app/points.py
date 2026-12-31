"""Shared point format for the OpenFX renderer and full-source exporter."""
import re


def decode_points(raw):
    if not raw or len(raw) % 13:
        raise ValueError("Incomplete point data")
    points = []
    for i in range(0, len(raw), 13):
        record = raw[i:i+13]
        if not re.fullmatch(rb"[+-][0-9]{12}", record):
            raise ValueError("Invalid point data")
        points.append((int(record[1:7])/1e6, int(record[7:])/1e6, int(record[0] == 43)))
    if not any(label for _, _, label in points):
        raise ValueError("Choose Add and click the subject first.")
    return tuple(points)


def pixels(points, width, height):
    return [[min(width-1, x*width), min(height-1, y*height), label]
            for x, y, label in points]
