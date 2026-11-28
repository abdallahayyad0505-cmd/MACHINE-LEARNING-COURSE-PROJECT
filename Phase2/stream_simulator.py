# ML 402331 - Phase 2 Stream Simulator (Software-Only Track)
# Student: Abdallah Ayyad (2310216)
# Replays room_occupancy_phase2.csv row-by-row like a live IoT sensor stream
# and saves the incoming readings to live_stream_log.csv.

import csv
import time

INPUT_FILE = "room_occupancy_phase2.csv"
OUTPUT_FILE = "live_stream_log.csv"
DELAY_SECONDS = 0.2   # Pause between readings (set to 0 for fast mode)
MAX_ROWS = 20         # Number of live rows to print in demo (set to None for all rows)


def run_stream(input_file=INPUT_FILE, output_file=OUTPUT_FILE, delay=DELAY_SECONDS, max_rows=MAX_ROWS):
    print("Starting live IoT sensor stream simulator...")
    print("Reading from:", input_file)
    print("Logging to:", output_file)

    with open(input_file, "r", newline="") as infile, open(output_file, "w", newline="") as outfile:
        reader = csv.reader(infile)
        writer = csv.writer(outfile)

        # Copy header row
        header = next(reader)
        writer.writerow(header)

        count = 0
        for row in reader:
            writer.writerow(row)
            count += 1
            print(f"[Reading {count}] Temp={row[0]} C, Humidity={row[1]}%, Light={row[2]} Lux, CO2={row[3]} ppm, Occupancy={row[5]}")

            if delay > 0:
                time.sleep(delay)

            if max_rows is not None and count >= max_rows:
                break

    print(f"Done! Logged {count} live sensor readings to {output_file}.")


if __name__ == "__main__":
    run_stream()
